"""Strictly fair 3-position RPG parallel-decoding trainer on the TIGER/Beauty/Toys/ML50K protocol."""
import csv
import hashlib
import math
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import freerec

freerec.declare(version="1.0.1")

cfg = freerec.parser.Parser()
cfg.add_argument("--sid-dir", type=str, required=True)
cfg.add_argument("--maxlen", type=int, default=20)
cfg.add_argument("--dropout-rate", type=float, default=0.1)
cfg.add_argument("--num-beams", type=int, default=30)
cfg.add_argument("--eval-batch-size", type=int, default=96)
cfg.add_argument("--rpg-dim", type=int, default=448)
cfg.add_argument("--rpg-layers", type=int, default=2)
cfg.add_argument("--rpg-heads", type=int, default=4)
cfg.add_argument("--rpg-graph-k", type=int, default=50)
cfg.add_argument("--rpg-graph-steps", type=int, default=5)
cfg.add_argument("--rpg-graph-overlap-weight", type=float, default=0.5,
                 help="Extra shared-identity set overlap; zero uses position-only graph")
cfg.add_argument("--valid-variant", type=str, default="enum")
cfg.add_argument("--result-file", type=str, default="")
cfg.set_defaults(
    description="RPG3",
    root="./data",
    dataset="Amazon2014Beauty_550_LOU",
    epochs=200,
    batch_size=512,
    optimizer="AdamW",
    lr=5e-4,
    weight_decay=1e-3,
    seed=2025,
    eval_freq=5,
)
cfg.compile()
if (not math.isfinite(cfg.rpg_graph_overlap_weight) or cfg.rpg_graph_overlap_weight < 0
        or cfg.rpg_graph_k < 1 or cfg.rpg_graph_steps < 1):
    raise ValueError('Invalid graph overlap weight or budget')

MAX_LEAF_ITEMS = 512


class RPG3(freerec.models.SeqRecArch):
    def __init__(self, dataset, codes: np.ndarray, meta: dict):
        super().__init__(dataset)
        N = self.Item.count
        assert codes.shape == (N, 3), f"Expected codes ({N}, 3), got {codes.shape}"
        self.M = 3
        self.shared = bool(meta["shared"])
        self.C = int(meta["num_pos_tokens"])
        self.pad_token_id = meta.get("pad_token_id", None)
        d = cfg.rpg_dim

        codes_t = torch.from_numpy(codes).long()
        self.register_buffer("codes", codes_t, persistent=False)

        emb_idx = torch.zeros(N + 1, 3, dtype=torch.long)
        if self.shared:
            V_emb = self.C
            emb_idx[1:] = codes_t + 1
        else:
            assert self.C == 256, f"Expected disjoint C=256, got {self.C}"
            V_emb = 3 * 256
            emb_idx[1:] = codes_t + torch.arange(3).unsqueeze(0) * 256 + 1
        self.register_buffer("emb_idx", emb_idx, persistent=False)

        self.tok_emb = nn.Embedding(V_emb + 1, d, padding_idx=0)
        self.pos = nn.Embedding(cfg.maxlen, d)
        layer = nn.TransformerEncoderLayer(
            d,
            cfg.rpg_heads,
            4 * d,
            cfg.dropout_rate,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.rpg_layers)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(cfg.dropout_rate)

        self.proj = nn.ModuleList([nn.Linear(d, d) for _ in range(3)])
        self.proj_ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.head_bias = nn.Parameter(torch.zeros(3, self.C))

        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        for p in self.proj:
            nn.init.normal_(p.weight, std=0.02)
            nn.init.zeros_(p.bias)
        with torch.no_grad():
            self.tok_emb.weight[0].zero_()

        g = torch.Generator(device="cpu").manual_seed(cfg.seed)
        tie_eps = (torch.rand(N + 1, generator=g) - 0.5) * 1e-4
        tie_eps[N] = 0.0
        self.register_buffer("tie_eps", tie_eps, persistent=False)

        self.valid_variant = cfg.valid_variant
        self.nbr = None
        self.root_rep = None
        self.valid_c0 = None
        self.trie_built = False

        # Precompute training item frequencies from train.txt only (never valid/test).
        train_path = Path(cfg.root) / "Processed" / cfg.dataset / "train.txt"
        train_freq = np.zeros(N, dtype=np.int64)
        with train_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                it = int(row["ITEM"])
                if 0 <= it < N:
                    train_freq[it] += 1
        self.train_freq = train_freq

    def sure_trainpipe(self, maxlen: int, batch_size: int):
        return (
            self.dataset.train()
            .shuffled_roll_seqs_source(minlen=2, maxlen=maxlen, keep_at_least_itself=True)
            .seq_train_yielding_pos_(start_idx_for_target=-1, end_idx_for_input=-1)
            .add_(offset=self.NUM_PADS, modified_fields=(self.ISeq,))
            .lpad_(maxlen, modified_fields=(self.ISeq,), padding_value=self.PADDING_VALUE)
            .batch_(batch_size)
            .tensor_()
        )

    def variants(self):
        return ["enum", "graph", "seeded_graph", "trie_beam"]

    def recommend_from_full(self, data):
        return self.score(data[self.ISeq], self.valid_variant)

    def recommend_from_pool(self, data):
        raise NotImplementedError

    def logp(self, seq: torch.Tensor) -> torch.Tensor:
        Bsz, S = seq.shape
        x = self.tok_emb(self.emb_idx[seq]).mean(2) + self.pos.weight[:S].unsqueeze(0)
        x = self.drop(x)
        causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=seq.device), 1)
        blocked = causal.unsqueeze(0) | seq.eq(0).unsqueeze(1)
        blocked = blocked & ~torch.eye(S, dtype=torch.bool, device=seq.device).unsqueeze(0)
        blocked = blocked.repeat_interleave(cfg.rpg_heads, 0)
        h = self.ln(self.encoder(x, mask=blocked)[:, -1])
        q = torch.stack([self.proj_ln[m](self.proj[m](h)) for m in range(3)], dim=1)
        if self.shared:
            E = self.tok_emb.weight[1:]
            logits = torch.einsum("bmd,cd->bmc", q, E) + self.head_bias
        else:
            E = self.tok_emb.weight[1:].view(3, 256, cfg.rpg_dim)
            logits = torch.einsum("bmd,mcd->bmc", q, E) + self.head_bias
        return F.log_softmax(logits, dim=-1)

    def fit(self, data):
        target = self.codes[data[self.IPos][:, 0]]
        lp = self.logp(data[self.ISeq])
        return {"rec_loss": -lp.gather(2, target.unsqueeze(-1)).mean()}

    def beam_to_scores(self, items: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        Bsz = items.size(0)
        N = self.Item.count
        valid = (items >= 0) & (items < N) & torch.isfinite(scores)
        pos_inf = scores.masked_fill(~valid, float("inf"))
        row_min = pos_inf.min(dim=1, keepdim=True).values
        row_min = torch.where(torch.isfinite(row_min), row_min, torch.zeros_like(row_min))
        safe_items = items.clamp(0, N)
        raised = torch.where(
            valid,
            (scores - row_min + 1.0) + self.tie_eps[safe_items],
            torch.full_like(scores, -1.0),
        )
        out = self.tie_eps.unsqueeze(0).expand(Bsz, -1).clone()
        out = out.scatter_reduce(1, safe_items, raised, reduce="amax", include_self=True)
        return out[:, :N]

    def item_scores(self, lp: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        c = self.codes[items]  # (B, K, 3)
        return lp.gather(2, c.transpose(1, 2)).sum(1) + self.tie_eps[items]

    def build_graph(self):
        N = self.Item.count
        dev = self.codes.device
        k = min(cfg.rpg_graph_k, N - 1)
        pos_oh = torch.zeros(N, 3 * self.C, device=dev)
        pos_oh.scatter_(1, self.codes + torch.arange(3, device=dev) * self.C, 1.0)
        if self.shared:
            set_mh = torch.zeros(N, self.C, device=dev)
            set_mh.scatter_(1, self.codes, 1.0)
            if self.pad_token_id is not None:
                set_mh[:, int(self.pad_token_id)] = 0.0
        nbr = []
        for s in range(0, N, 2048):
            sim = pos_oh[s : s + 2048] @ pos_oh.t()
            if self.shared:
                sim = sim + cfg.rpg_graph_overlap_weight * (set_mh[s : s + 2048] @ set_mh.t())
            sim[torch.arange(sim.size(0), device=dev), torch.arange(s, s + sim.size(0), device=dev)] = -1.0
            nbr.append(sim.topk(k, dim=1).indices)
        self.nbr = torch.cat(nbr, dim=0)

        # Build valid pos-0 roots and training-frequency representative per root.
        c0_np = self.codes[:, 0].detach().cpu().numpy()
        groups = defaultdict(list)
        for i, c0 in enumerate(c0_np.tolist()):
            groups[c0].append(i)
        valid_c0 = torch.zeros(self.C, dtype=torch.bool, device=dev)
        root_rep = torch.full((self.C,), -1, dtype=torch.long, device=dev)
        for c0, items in groups.items():
            valid_c0[c0] = True
            best_i = max(items, key=lambda idx: (int(self.train_freq[idx]), -idx))
            root_rep[c0] = best_i
        self.valid_c0 = valid_c0
        self.root_rep = root_rep

    def graph_walk(self, lp: torch.Tensor, beam: torch.Tensor) -> torch.Tensor:
        b = min(cfg.num_beams, self.Item.count)
        top = None
        for _ in range(cfg.rpg_graph_steps):
            cand = torch.cat([beam, self.nbr[beam].flatten(1)], dim=1)
            cand, _ = cand.sort(dim=1)
            sc = self.item_scores(lp, cand)
            dup = torch.zeros_like(cand, dtype=torch.bool)
            dup[:, 1:] = cand[:, 1:].eq(cand[:, :-1])
            sc = sc.masked_fill(dup, float("-inf"))
            top, idx = sc.topk(b, dim=1)
            beam = cand.gather(1, idx)
        return self.beam_to_scores(beam, top)

    def build_trie(self):
        N = self.Item.count
        dev = self.codes.device
        codes_np = self.codes.detach().cpu().numpy()
        tie_np = self.tie_eps.detach().cpu().numpy()

        c0_to_pairs = defaultdict(dict)
        u2_to_triples = defaultdict(dict)
        u3_to_items = defaultdict(list)
        pair_to_u2 = {}
        triple_to_u3 = {}

        for i in range(N):
            c0, c1, c2 = int(codes_np[i, 0]), int(codes_np[i, 1]), int(codes_np[i, 2])
            p2 = (c0, c1)
            if p2 not in pair_to_u2:
                u2 = len(pair_to_u2)
                pair_to_u2[p2] = u2
                c0_to_pairs[c0][c1] = u2
            else:
                u2 = pair_to_u2[p2]
            p3 = (c0, c1, c2)
            if p3 not in triple_to_u3:
                u3 = len(triple_to_u3)
                triple_to_u3[p3] = u3
                u2_to_triples[u2][c2] = u3
            else:
                u3 = triple_to_u3[p3]
            u3_to_items[u3].append(i)

        U2 = len(pair_to_u2)
        U3 = len(triple_to_u3)

        if self.valid_c0 is None:
            valid_c0 = torch.zeros(self.C, dtype=torch.bool, device=dev)
            for c0 in c0_to_pairs:
                valid_c0[c0] = True
            self.valid_c0 = valid_c0

        deg1_max = max(len(v) for v in c0_to_pairs.values())
        child1_c1 = torch.zeros(self.C, deg1_max, dtype=torch.long)
        child1_u2 = torch.full((self.C, deg1_max), -1, dtype=torch.long)
        for c0, mp in c0_to_pairs.items():
            for j, (c1, u2) in enumerate(sorted(mp.items())):
                child1_c1[c0, j] = c1
                child1_u2[c0, j] = u2

        deg2_max = max(len(v) for v in u2_to_triples.values())
        child2_c2 = torch.zeros(U2, deg2_max, dtype=torch.long)
        child2_u3 = torch.full((U2, deg2_max), -1, dtype=torch.long)
        for u2, mp in u2_to_triples.items():
            for j, (c2, u3) in enumerate(sorted(mp.items())):
                child2_c2[u2, j] = c2
                child2_u3[u2, j] = u3

        max_coll = max(min(len(v), MAX_LEAF_ITEMS) for v in u3_to_items.values())
        u3_items = torch.full((U3, max_coll), N, dtype=torch.long)
        for u3, items in u3_to_items.items():
            items_sorted = sorted(items, key=lambda idx: (-float(tie_np[idx]), idx))[:MAX_LEAF_ITEMS]
            u3_items[u3, : len(items_sorted)] = torch.tensor(items_sorted, dtype=torch.long)

        self.child1_c1 = child1_c1.to(dev)
        self.child1_u2 = child1_u2.to(dev)
        self.child2_c2 = child2_c2.to(dev)
        self.child2_u3 = child2_u3.to(dev)
        self.u3_items = u3_items.to(dev)
        self.trie_built = True

    def score_trie_beam(self, lp: torch.Tensor) -> torch.Tensor:
        if not self.trie_built:
            self.build_trie()
        Bsz = lp.size(0)
        N = self.Item.count
        b = cfg.num_beams

        s0 = lp[:, 0].masked_fill(~self.valid_c0.unsqueeze(0), float("-inf"))
        k1 = min(b, int(self.valid_c0.sum()))
        sc1, c0_sel = s0.topk(k1, dim=1)

        c1s = self.child1_c1[c0_sel]
        u2s = self.child1_u2[c0_sel]
        lp1 = lp[:, 1].gather(1, c1s.view(Bsz, -1)).view(Bsz, k1, -1)
        cand_sc2 = (sc1.unsqueeze(-1) + lp1).masked_fill(u2s.lt(0), float("-inf"))
        k2 = min(b, cand_sc2.size(1) * cand_sc2.size(2))
        sc2, idx2 = cand_sc2.view(Bsz, -1).topk(k2, dim=1)
        u2_sel = u2s.view(Bsz, -1).gather(1, idx2)
        u2_valid = u2_sel >= 0

        u2_safe = u2_sel.clamp_min(0)
        c2s = self.child2_c2[u2_safe]
        u3s = self.child2_u3[u2_safe].masked_fill(~u2_valid.unsqueeze(-1), -1)
        lp2 = lp[:, 2].gather(1, c2s.view(Bsz, -1)).view(Bsz, k2, -1)
        cand_sc3 = (sc2.unsqueeze(-1) + lp2).masked_fill(u3s.lt(0), float("-inf"))
        k3 = min(b, cand_sc3.size(1) * cand_sc3.size(2))
        sc3, idx3 = cand_sc3.view(Bsz, -1).topk(k3, dim=1)
        u3_sel = u3s.view(Bsz, -1).gather(1, idx3)
        u3_valid = u3_sel >= 0

        items_leaf = self.u3_items[u3_sel.clamp_min(0)]
        items_leaf = torch.where(u3_valid.unsqueeze(-1), items_leaf, torch.full_like(items_leaf, N))
        item_sc = sc3.unsqueeze(-1).expand_as(items_leaf)
        item_sc = torch.where(items_leaf < N, item_sc, torch.full_like(item_sc, float("-inf")))
        return self.beam_to_scores(items_leaf.view(Bsz, -1), item_sc.view(Bsz, -1))

    def score(self, seq: torch.Tensor, variant: str) -> torch.Tensor:
        lp = self.logp(seq)
        N = self.Item.count
        if variant == "enum":
            s = lp[:, 0].index_select(1, self.codes[:, 0])
            s = s + lp[:, 1].index_select(1, self.codes[:, 1])
            s = s + lp[:, 2].index_select(1, self.codes[:, 2])
            s = s - s.max(dim=1, keepdim=True).values
            return s + self.tie_eps[:N].unsqueeze(0)
        if variant == "trie_beam":
            return self.score_trie_beam(lp)
        if self.nbr is None:
            self.build_graph()
        Bsz = seq.size(0)
        b = min(cfg.num_beams, N)
        if variant == "graph":
            g = torch.Generator(device="cpu").manual_seed(cfg.seed)
            beam = torch.randperm(N, generator=g)[:b].to(seq.device).unsqueeze(0).expand(Bsz, -1)
            return self.graph_walk(lp, beam)
        if variant == "seeded_graph":
            k_seed = min(b, int(self.valid_c0.sum()))
            s0 = lp[:, 0].masked_fill(~self.valid_c0.unsqueeze(0), float("-inf"))
            top_c0 = s0.topk(k_seed, dim=1).indices
            beam = self.root_rep[top_c0]
            return self.graph_walk(lp, beam)
        raise ValueError(f"Unknown variant: {variant}")


class CoachForRPG3(freerec.launcher.Coach):
    def train_per_epoch(self, epoch: int):
        for data in self.dataloader:
            data = self.dict_to_device(data)
            loss = self.model(data)["rec_loss"]
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.monitor(loss.item(), n=len(data[self.User]), reduction="mean", mode="train", pool=["LOSS"])


@torch.no_grad()
def posthoc(model, pipe, remove_seen, device):
    model.eval()
    ks = (1, 5, 10, 20)
    res = {v: {f"{m}@{k}": 0.0 for m in ("HR", "NDCG") for k in ks} for v in model.variants()}
    secs = {v: 0.0 for v in model.variants()}
    n = 0
    for data in pipe:
        data = {f: (x.to(device) if isinstance(x, torch.Tensor) else x) for f, x in data.items()}
        seq = data[model.ISeq]
        seen = model.Item.to_csr(data[model.ISeen]).to(device).to_dense().bool()
        target = model.Item.to_csr(data[model.IUnseen]).to(device).to_dense()
        n += seq.size(0)
        for v in model.variants():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            s = model.score(seq, v)
            torch.cuda.synchronize()
            secs[v] += time.perf_counter() - t0
            if remove_seen:
                s = s.masked_fill(seen, float("-inf"))
            top = s.topk(max(ks), dim=1).indices
            hit = target.gather(1, top)
            ntar = target.sum(1).clamp_min(1)
            disc = 1.0 / torch.log2(torch.arange(2, max(ks) + 2, device=device).float())
            for k in ks:
                res[v][f"HR@{k}"] += float((hit[:, :k].sum(1) > 0).float().sum())
                idcg = torch.stack([disc[: int(min(k, t))].sum() for t in ntar.tolist()])
                res[v][f"NDCG@{k}"] += float(((hit[:, :k] * disc[:k]).sum(1) / idcg).sum())
    if n == 0:
        raise ValueError("No evaluation users")
    for v in res:
        raw = dict(res[v])
        for key in res[v]:
            res[v][key] /= n
        res[v]["ms_per_user"] = 1000.0 * secs[v] / n
        res[v]["n_eval_users"] = n
        for k in ks:
            res[v][f"hits@{k}"] = int(raw[f"HR@{k}"])
            res[v][f"ndcg_sum@{k}"] = raw[f"NDCG@{k}"]
    return res


def main():
    result_path = Path(cfg.result_file).resolve() if cfg.result_file else None
    try:
        dataset = getattr(freerec.data.datasets, cfg.dataset)(root=cfg.root)
    except AttributeError:
        dataset = freerec.data.datasets.RecDataSet(cfg.root, cfg.dataset, tasktag=cfg.tasktag)

    sid_dir = Path(cfg.sid_dir).resolve()
    codes = np.load(sid_dir / "codes.npy")
    sid_meta = json.loads((sid_dir / "META.json").read_text())
    model = RPG3(dataset, codes, sid_meta)

    meta = {
        "dataset": cfg.dataset,
        "sid_method": sid_meta.get("method", sid_dir.name),
        "M": 3,
        "shared": bool(model.shared),
        "C": int(model.C),
        "unique_sids": int(sid_meta.get("unique_sids", -1)),
        "collision_rate": float(sid_meta.get("collision_rate", -1.0)),
        "params": int(sum(p.numel() for p in model.parameters())),
        "valid_variant": model.valid_variant,
        "num_beams": int(cfg.num_beams),
    }
    print("[RPG3] meta", json.dumps(meta), flush=True)

    trainpipe = model.sure_trainpipe(cfg.maxlen, cfg.batch_size)
    validpipe = model.sure_validpipe(cfg.maxlen, ranking=cfg.ranking, batch_size=cfg.eval_batch_size)
    testpipe = model.sure_testpipe(cfg.maxlen, ranking=cfg.ranking, batch_size=cfg.eval_batch_size)
    coach = CoachForRPG3(
        dataset=dataset,
        trainpipe=trainpipe,
        validpipe=validpipe,
        testpipe=testpipe,
        model=model,
        cfg=cfg,
    )
    coach.fit()

    device = next(model.parameters()).device
    checkpoint = Path(cfg.LOG_PATH) / cfg.BEST_FILENAME
    with checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state, strict=False)
    model.build_graph()
    model.build_trie()
    out = {
        "meta": meta,
        "cfg": {k: str(v) for k, v in vars(cfg).items() if not k.isupper()},
        "best_epoch": coach._best_epoch,
        "checkpoint_sha256": checkpoint_sha256,
        "remove_seen": bool(coach.remove_seen),
        "valid": posthoc(
            model,
            model.sure_validpipe(cfg.maxlen, ranking="full", batch_size=cfg.eval_batch_size),
            coach.remove_seen,
            device,
        ),
        "test": posthoc(
            model,
            model.sure_testpipe(cfg.maxlen, ranking="full", batch_size=cfg.eval_batch_size),
            coach.remove_seen,
            device,
        ),
    }
    print("[RPG3] RESULT", json.dumps(out), flush=True)
    final_path = result_path or Path(os.path.join(cfg.LOG_PATH, "RESULT_RPG3.json"))
    final_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
