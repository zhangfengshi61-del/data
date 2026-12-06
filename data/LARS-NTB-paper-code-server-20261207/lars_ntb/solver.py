"""Exact LARS-Lasso inner solves for 0.5 ||y - a D||^2 + lambda ||a||_1.

Dictionary atoms are rows. Coefficient-drop events use sklearn's Lasso path,
not a truncated LAR path. Solves run in CPU float64; outputs are detached.
"""
from dataclasses import dataclass
import warnings
import numpy as np
import torch
from joblib import Parallel, delayed, parallel_config
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lars_path, lars_path_gram
from threadpoolctl import threadpool_limits
from .lean_lars import lean_lars_path_gram
from .shared_solver_buffers import shared_buffers

USE_LEAN_KERNEL = True
USE_SHARED_BUFFERS = True
CHUNKS_PER_WORKER = 8


@dataclass
class SolveResult:
    coefficients: torch.Tensor
    max_kkt_violation: float
    mean_active: float
    zero_fraction: float
    convergence_warnings: int
    retried_solves: int
    polished_endpoints: int


def kkt_errors(y, d, a, penalty, threshold=1e-9):
    correlation = (y - a @ d) @ d.T
    active = np.abs(a) > threshold
    error = np.where(active, np.abs(correlation - penalty * np.sign(a)),
                     np.maximum(np.abs(correlation) - penalty, 0.0))
    return error.max(axis=1)


def kkt_violation(y, d, a, penalty, threshold=1e-9):
    return float(kkt_errors(y, d, a, penalty, threshold).max(initial=0.0))


def _endpoint(alphas, path, alpha):
    if alpha >= alphas[0]:
        return np.zeros(path.shape[0])
    below = np.flatnonzero(alphas <= alpha)
    if not len(below):
        return path[:, -1]
    j = int(below[0])
    if j == 0 or alphas[j - 1] == alphas[j]:
        return path[:, j]
    weight = (alpha - alphas[j]) / (alphas[j - 1] - alphas[j])
    return weight * path[:, j - 1] + (1.0 - weight) * path[:, j]


def _one(correlation, gram, dimension, penalty, max_iter, lean=True):
    alpha = penalty / dimension
    with warnings.catch_warnings(record=True) as caught:
        # Collinear atoms can trigger a warning even with a valid endpoint.
        # Keep its count; accept the endpoint only after the independent KKT check.
        warnings.simplefilter('always', ConvergenceWarning)
        path_solver = lean_lars_path_gram if lean else lars_path_gram
        alphas, _, path = path_solver(
            correlation.copy(), gram, n_samples=dimension,
            # Go slightly beyond the requested lambda, then interpolate on the
            # true piecewise-linear path. This avoids sklearn's stopping-alpha
            # tolerance truncating the path just above/below our endpoint.
            method='lasso', alpha_min=max(0., alpha - 1e-6),
            max_iter=max_iter, copy_Gram=True, return_path=True)
        coef = _endpoint(alphas, path, alpha)
    return np.asarray(coef, dtype=np.float64).reshape(-1), len(caught)


def _chunk(correlations, gram, dimension, penalty, max_iter, lean=True):
    # One Gram transfer per block instead of one serialization per item.
    # Process workers run single-thread BLAS; sample order remains unchanged.
    with threadpool_limits(limits=1):
        return [_one(c, gram, dimension, penalty, max_iter, lean) for c in correlations]


def _parallel_values(correlations, gram, dimension, penalty, max_iter, n_jobs, backend):
    if backend == 'threads':
        return Parallel(n_jobs=n_jobs, prefer='threads')(
            delayed(_one)(c, gram, dimension, penalty, max_iter) for c in correlations)
    if backend != 'processes':
        raise ValueError('solver backend must be processes or threads')
    # Joblib reuses its loky executor across the many residual-stage calls.
    # Shared read-only memmaps avoid repeatedly copying the dictionary Gram.
    tasks = n_jobs * CHUNKS_PER_WORKER
    chunk_size = max(16, (len(correlations) + tasks - 1) // tasks)

    def run(correlations_view, gram_view, max_nbytes):
        with parallel_config(backend='loky', n_jobs=n_jobs, inner_max_num_threads=1):
            return Parallel(batch_size=1, max_nbytes=max_nbytes, mmap_mode='r')(
                delayed(_chunk)(correlations_view[start:start + chunk_size], gram_view,
                                dimension, penalty, max_iter, USE_LEAN_KERNEL)
                for start in range(0, len(correlations_view), chunk_size))

    if USE_SHARED_BUFFERS:
        with shared_buffers().stage(correlations, gram) as (correlations_view, gram_view):
            blocks = run(correlations_view, gram_view, None)
    else:
        blocks = run(correlations, gram, '64K')
    return [value for block in blocks for value in block]


@torch.no_grad()
def lasso_code(target, dictionary, penalty=0.05, *, n_jobs=1,
               max_iter=2048, kkt_tolerance=1e-5, backend='processes'):
    if target.ndim != 2 or dictionary.ndim != 2 or target.shape[1] != dictionary.shape[1]:
        raise ValueError('target and dictionary must be matrices with equal feature dimension')
    if not len(target) or not len(dictionary) or penalty <= 0 or max_iter < 1:
        raise ValueError('nonempty inputs, positive penalty and max_iter required')
    if not isinstance(n_jobs, int) or n_jobs < 1:
        raise ValueError('n_jobs must be a positive integer')
    if not torch.isfinite(target).all() or not torch.isfinite(dictionary).all():
        raise ValueError('inputs must be finite')
    y = target.detach().cpu().double().numpy()
    d = dictionary.detach().cpu().double().numpy()
    # Exactly identical/opposite atoms are equivalent with signed coefficients.
    # Remove only exact duplicates during the solve, then scatter back to the
    # original alphabet. This preserves the Lasso objective and avoids singular
    # duplicate regressors; the lowest original ID is the representative.
    representatives, seen = [], set()
    for index, atom in enumerate(d):
        nonzero = np.flatnonzero(atom)
        canonical = atom.copy()
        if len(nonzero) and canonical[nonzero[0]] < 0:
            canonical *= -1
        canonical[canonical == 0] = 0.0
        key = canonical.tobytes()
        if key not in seen:
            seen.add(key)
            representatives.append(index)
    reduced = d[representatives]
    with threadpool_limits(limits=1):
        gram = reduced @ reduced.T
        correlations = y @ reduced.T
        if n_jobs == 1:
            values = [_one(c, gram, y.shape[1], penalty, max_iter) for c in correlations]
        else:
            values = _parallel_values(correlations, gram, y.shape[1], penalty,
                                      max_iter, n_jobs, backend)
        a = np.zeros((len(y), len(d)), dtype=np.float64)
        a[:, representatives] = np.stack([value[0] for value in values])
        errors = kkt_errors(y, d, a, penalty)
        retried = np.flatnonzero(errors > kkt_tolerance)
        warning_count = sum(value[1] for value in values)
        for row in retried:
            # Near-collinear directions can lose accuracy in sufficient-statistic
            # updates. Recompute that row from the original design matrix with
            # LARS-Lasso again. No ridge or alternate optimization objective.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                alpha = penalty / y.shape[1]
                alphas, _, path = lars_path(
                    np.asfortranarray(reduced.T), y[row].copy(), Gram=None,
                    method='lasso', alpha_min=max(0., alpha - 1e-6),
                    max_iter=max_iter, return_path=True)
                coefficient = _endpoint(alphas, path, alpha)
            a[row] = 0.0
            a[row, representatives] = np.asarray(coefficient).reshape(-1)
            warning_count += len(caught)
        if len(retried):
            errors[retried] = kkt_errors(y[retried], d, a[retried], penalty)
        polished_count = 0
        for row in np.flatnonzero(errors > kkt_tolerance):
            # sklearn can stop within its alpha-path tolerance, just short of
            # the requested lambda. Solve the final active-set stationarity
            # equations at that exact lambda. Accept only unchanged signs and
            # the full-dictionary KKT check below.
            active = np.flatnonzero(np.abs(a[row]) > 1e-9)
            if not len(active):
                continue
            atoms = d[active]
            values = np.linalg.lstsq(atoms @ atoms.T,
                                    atoms @ y[row] - penalty * np.sign(a[row, active]),
                                    rcond=None)[0]
            if np.all(np.sign(values) == np.sign(a[row, active])):
                a[row, active] = values
                polished_count += 1
                errors[row] = kkt_errors(y[row:row + 1], d, a[row:row + 1], penalty)[0]
        violation = float(errors.max(initial=0.0))
    if not np.isfinite(a).all() or violation > kkt_tolerance:
        raise RuntimeError(f'LARS-Lasso inner solve failed KKT check: {violation:.3g} '
                           f'> {kkt_tolerance}; no approximate fallback was used')
    active = np.abs(a) > 1e-8
    return SolveResult(torch.as_tensor(a, dtype=target.dtype, device=target.device),
                       violation, float(active.sum(1).mean()), float((~active.any(1)).mean()),
                       warning_count, len(retried), polished_count)
