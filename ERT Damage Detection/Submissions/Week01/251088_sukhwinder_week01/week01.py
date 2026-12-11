"""Week 1 assignment: least squares on a two-layer composite bar."""
import numpy as np


def design_matrix(x, d, L, J, offset=True):
    """Design matrix for unknowns (rho1, rho2[, v0]).
    Column 1: J * max(d - x, 0)
    Column 2: J * (L - max(x, d))
    Column 3: ones (only if offset=True)
    """
    x = np.asarray(x, dtype=float).ravel()
    col1 = J * np.maximum(d - x, 0.0)
    col2 = J * (L - np.maximum(x, d))
    cols = [col1, col2]
    if offset:
        cols.append(np.ones_like(x))
    return np.column_stack(cols)


def solve_normal(A, b):
    """Solve min ||A theta - b|| with the normal equations (A^T A) theta = A^T b."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.solve(A.T @ A, A.T @ b)


def solve_lstsq(A, b):
    """Solve min ||A theta - b|| with np.linalg.lstsq."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fit_bar(x, v, d, L, current, area, offset=True):
    """Return {'sigma1', 'sigma2', 'v0'}; v0 is 0.0 when offset=False."""
    J = current / area
    A = design_matrix(x, d, L, J, offset=offset)
    theta = solve_lstsq(A, np.asarray(v, dtype=float).ravel())
    rho1, rho2 = theta[0], theta[1]
    v0 = float(theta[2]) if offset else 0.0
    return {"sigma1": float(1.0 / rho1), "sigma2": float(1.0 / rho2), "v0": v0}
