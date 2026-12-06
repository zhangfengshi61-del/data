"""Same installed sklearn LARS core, with less float64 LAPACK dispatch overhead.

No installed module is modified. Unsupported dependency versions use the public
sklearn implementation. The private fast path is guarded by exact source hashes.
"""
import hashlib
import inspect
import types
import numpy as np
import scipy.linalg as linalg
import scipy.linalg._basic as basic
from scipy.linalg.lapack import dtrtrs
from sklearn.linear_model import lars_path_gram
import sklearn.linear_model._least_angle as least_angle


EXPECTED_LARS = '5de0f3a62fc02221d4d2697582b22f4ffbec193f54023ff4b974a96910b14d66'
EXPECTED_TRIANGULAR = '873270b83ea114515d78e8a6ddbb8cb3d0fab62fe61bba99b3680d0562d362b9'


def _triangular(a, b, trans=0, lower=False, unit_diagonal=False,
                overwrite_b=False, check_finite=True):
    if (a.dtype != np.float64 or b.dtype != np.float64 or a.ndim != 2
            or b.ndim != 1 or check_finite):
        return linalg.solve_triangular(a, b, trans=trans, lower=lower,
                                      unit_diagonal=unit_diagonal,
                                      overwrite_b=overwrite_b, check_finite=check_finite)
    # Same orientation, LAPACK routine and flags as SciPy's _solve_triangular.
    trans = {'N': 0, 'T': 1, 'C': 2}.get(trans, trans)
    if a.flags.f_contiguous or trans == 2:
        x, info = dtrtrs(a, b, overwrite_b=overwrite_b, lower=lower,
                        trans=trans, unitdiag=unit_diagonal)
    else:
        x, info = dtrtrs(a.T, b, overwrite_b=overwrite_b, lower=not lower,
                        trans=not trans, unitdiag=unit_diagonal)
    if info == 0:
        return x
    if info > 0:
        raise np.linalg.LinAlgError(f'singular matrix: resolution failed at diagonal {info-1}')
    raise ValueError(f'illegal value in {-info}-th argument of internal trtrs')


class _LinalgFacade:
    solve_triangular = staticmethod(_triangular)

    def __getattr__(self, name):
        return getattr(linalg, name)


def _build_core():
    try:
        original = least_angle._lars_path_solver
        if hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != EXPECTED_LARS:
            return None
        if hashlib.sha256(inspect.getsource(basic._solve_triangular).encode()).hexdigest() != EXPECTED_TRIANGULAR:
            return None
        namespace = dict(original.__globals__)
        namespace['linalg'] = _LinalgFacade()
        core = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__)
        core.__kwdefaults__ = original.__kwdefaults__
        return core
    except (AttributeError, OSError, TypeError):
        return None


_CORE = _build_core()
FAST_KERNEL_AVAILABLE = _CORE is not None


def lean_lars_path_gram(Xy, Gram, **kwargs):
    if _CORE is None:
        return lars_path_gram(Xy, Gram, **kwargs)
    return _CORE(X=None, y=None, Xy=Xy, Gram=Gram, **kwargs)
