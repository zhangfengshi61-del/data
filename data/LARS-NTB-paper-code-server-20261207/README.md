# LARS–NTB

Research code for **Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation**. Build shared sparse semantic IDs with LARS, reorder them with NTB, and train TIGER or adapted three-token RPG.

## Installation

Use Python 3.11 and a suitable PyTorch build.

```bash
pip install -r requirements-encoder.txt
pip install -r requirements-recommender.txt
python -m unittest discover -s tests -v
```

## Data

Supply precomputed item-aligned content embeddings and preprocessed FreeRec data under `data/Processed/<dataset>/`, including `train.txt`, `valid.txt`, `test.txt`, `item.txt` and `schema.pkl`. Embedding row indices must match zero-based item IDs. Training TSV records must be chronological and contiguous by user (USER, ITEM columns). Beauty/Toys use Sentence-T5-XL title/category/brand features; MicroLens50K uses titles.

## Quick start

Build both LARS and LARS–NTB semantic IDs:

```bash
python -m lars_ntb --profile beauty-tiger \
  --embeddings data/beauty_embeddings.npy \
  --train data/Processed/Amazon2014Beauty_550_LOU/train.txt \
  --output outputs/beauty-sids
```

Train both methods with seeds 0–4, reusing the same dictionary and encoding:

```bash
for seed in 0 1 2 3 4; do
  for method in lars ntb; do
    python train_recommender.py --profile beauty-tiger \
      --method "$method" --data-root data --encoding outputs/beauty-sids \
      --seed "$seed" --output "outputs/beauty-$method-s$seed"
  done
done
```

Available profiles: `beauty-tiger`, `toys-tiger`, `microlens-tiger`, `beauty-rpg`, `toys-rpg`, `microlens-rpg`. For each profile use the corresponding dataset and encoding. If varying the encoder seed, construct the corresponding SIDs separately.

## Configuration

Common defaults and dataset/backbone overrides are in [configs/protocols.json](configs/protocols.json). Model settings are in [configs/tiger.yaml](configs/tiger.yaml) and [configs/rpg.yaml](configs/rpg.yaml). The shared dictionary defaults to 768 atoms; activity epsilon is 1e-8, lambda is 0.05, rho is 0.8, and TIGER beam width is 30. LARS and NTB share the same default learning rate within each profile.

Use command-line arguments to override defaults without editing source. Examples: encoder `--dictionary-size 512 --epsilon 1e-8 --penalty 0.05 --rho 0.8`; trainer `--lr 0.00025 --beam 30 --seed 2`. Run either entry point with `--help` for all options. A frozen dictionary can be reused via `--dictionary`; a custom trainer YAML can be supplied via `--config`.

NTB fixes the root and support. The default C2 accounting excludes second-position PAD; use `--pad-loads include` to include these fixed buckets. TIGER defaults to ordinary search on Beauty/Toys and the constrained implementation on MicroLens50K (also differing in precision); use `--tiger-search` to select the implementation. RPG defaults to a shared set-overlap weight of 0.5; use `--graph-overlap-weight 0` for a position-only graph. RPG selects checkpoints by enum validation and exports each evaluation variant separately, including seeded_graph. Seeded perturbations break score ties.

## Outputs and reproducibility

Encoding exports both SID tables, the dictionary and MANIFEST.json. Use `--dry-run` on the training launcher to inspect the resolved configuration. Runs save launch.json, the trainer configuration snapshot and hashes of inputs; RPG additionally saves rpg_result.json with metrics, evaluation denominators, hit counts, NDCG sums and checkpoint hash. TIGER metrics are reported by FreeRec.

The defaults reflect the manuscript's stated numerical settings; they do not certify previously reported scores. Historical code and configuration are available in Git history; see [PROVENANCE.md](PROVENANCE.md). The original GPU logs, processed data and all external baseline implementations are not included.
