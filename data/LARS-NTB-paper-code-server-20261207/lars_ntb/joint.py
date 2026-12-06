"""Fixed spherical dictionary and Lasso-LARS encoding, using row conventions.

X: Nxd, D: Kxd, A: NxK. J=0.5*||X-A@D||_F^2+lambda*||A||_1.
The paper freezes D before solving for the coefficients A.
"""
from dataclasses import dataclass
import torch
from .solver import lasso_code




@dataclass
class JointConfig:
    words: int = 256
    penalty: float = .05
    sid_length: int = 3
    support_tolerance: float = 1e-8
    encode_sign: bool = False
    seed: int = 2025
    kmeans_iterations: int = 20
    solve_batch_size: int = 1024
    solver_jobs: int = 24
    solver_max_iter: int = 2048
    kkt_tolerance: float = 1e-5

    def __post_init__(self):
        if min(self.words, self.sid_length, self.kmeans_iterations, self.solve_batch_size,
               self.solver_jobs, self.solver_max_iter) < 1:
            raise ValueError('dimensions, batch sizes and iteration budgets must be positive')
        if self.penalty <= 0 or self.kkt_tolerance <= 0 or self.support_tolerance < 0:
            raise ValueError('penalty/KKT tolerance must be positive; support tolerance nonnegative')


def normalize_embeddings(features):
    x = torch.as_tensor(features, dtype=torch.float64, device='cpu').detach().clone()
    if x.ndim != 2 or not len(x) or not x.shape[1] or not torch.isfinite(x).all():
        raise ValueError('embeddings must be a nonempty finite matrix')
    norms = x.norm(dim=-1, keepdim=True)
    if (norms <= 1e-12).any():
        raise ValueError('zero embedding has no spherical direction')
    return x / norms


@torch.no_grad()
def spherical_kmeans(x, words, iterations=20, seed=2025):
    if len(x) < words or words < 1:
        raise ValueError('KMeans requires at least K items')
    if not torch.allclose(x.norm(dim=-1), torch.ones(len(x), dtype=x.dtype), atol=1e-10):
        raise ValueError('Spherical KMeans input must already be L2-normalized')
    generator = torch.Generator().manual_seed(seed)
    centers = x[torch.randperm(len(x), generator=generator)[:words]].clone()
    for _ in range(iterations):
        ids = (x @ centers.T).argmax(-1)
        sums = torch.zeros_like(centers).index_add_(0, ids, x)
        empty = sums.norm(dim=-1) <= 1e-12
        if empty.any():
            sums[empty] = x[torch.randperm(len(x), generator=generator)[:int(empty.sum())]]
        centers = sums / sums.norm(dim=-1, keepdim=True)
    return centers


def objective(x, dictionary, coefficients, penalty):
    residual = x - coefficients @ dictionary
    fit = .5 * float(residual.square().sum())
    l1 = penalty * float(coefficients.abs().sum())
    return {'objective_sum': fit + l1, 'fit_sum': fit, 'l1_sum': l1,
            'objective_per_item': (fit + l1) / len(x),
            'reconstruction_mse_per_item': 2 * fit / len(x)}


@torch.no_grad()
def encode_all(x, dictionary, config, progress=None):
    """D stays fixed until every item has been solved and full A is assembled."""
    if dictionary.shape != (config.words, x.shape[1]):
        raise ValueError('dictionary shape does not match configuration/input')
    pieces = []
    maximum, warnings, retries, polished = 0., 0, 0, 0
    for start in range(0, len(x), config.solve_batch_size):
        result = lasso_code(x[start:start + config.solve_batch_size], dictionary, config.penalty,
                            n_jobs=config.solver_jobs, max_iter=config.solver_max_iter,
                            kkt_tolerance=config.kkt_tolerance, backend='processes')
        pieces.append(result.coefficients)
        maximum = max(maximum, result.max_kkt_violation)
        warnings += result.convergence_warnings
        retries += result.retried_solves
        polished += result.polished_endpoints
        if progress:
            progress(min(start + config.solve_batch_size, len(x)), len(x))
    a = torch.cat(pieces)
    active = a.abs() > config.support_tolerance
    return a, {'max_kkt_violation': maximum, 'active_per_item': float(active.sum(-1).double().mean()),
               'zero_fraction': float((~active.any(-1)).double().mean()),
               'solver_warning_count': warnings, 'retried_solves': retries, 'polished_endpoints': polished}


def coefficients_to_sid(a, length, tolerance=1e-8, encode_sign=False):
    """One support, descending |a|; ties by atom ID; a reserved PAD fills short SIDs."""
    if a.ndim != 2 or length < 1 or tolerance < 0:
        raise ValueError('invalid SID arguments')
    n, words = a.shape
    pad_id = words * (2 if encode_sign else 1)
    ids = torch.full((n, length), pad_id, dtype=torch.long)
    order = torch.argsort(a.abs(), dim=-1, descending=True, stable=True)
    count = min(length, words)
    chosen = order[:, :count]
    values = a.gather(1, chosen)
    support = values.abs() > tolerance
    tokens = chosen * 2 + (values < 0).long() if encode_sign else chosen
    ids[:, :count] = torch.where(support, tokens, pad_id)
    return ids


def sid_statistics(ids, pad_id):
    ppls, used, pad_fractions = [], [], []
    for column in ids.T:
        counts = torch.bincount(column, minlength=pad_id + 1).float()
        p = counts / counts.sum()
        ppls.append(float(torch.exp(-(p * (p + 1e-8).log()).sum())))
        used.append(int((counts[:pad_id] > 0).sum()))
        pad_fractions.append(float((column == pad_id).double().mean()))
    return {'ppl': sum(ppls) / len(ppls), 'per_position_ppl': ppls,
            'unique_direction_tokens_per_position': used, 'pad_fraction_per_position': pad_fractions,
            'collision_rate': 1. - len(torch.unique(ids, dim=0)) / len(ids),
            'unique_sids': len(torch.unique(ids, dim=0)), 'items': len(ids),
            'ppl_definition': 'mean entropy perplexity over ordered SID positions, including dedicated PAD'}


def make_vocab(ids):
    # One dictionary: a global direction has the SAME token at every rank.
    # Numeric protocol keeps the existing converter/T5 source unchanged.
    return {f'item_{i}': [f'<sid_0_{token}>' for token in row] for i, row in enumerate(ids.tolist())}
