"""Absorbing two-boundary log-price law in physical variance time."""

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import log_ndtr


def image_flux(distance, variance, drift):
    """Integrated outgoing flux at zero from the exact reflected neutral kernel."""
    value = np.zeros(len(distance))
    scale = np.sqrt(variance)
    for period in range(-2, 3):
        signed = distance + 2 * period
        a = np.abs(signed)
        down = log_ndtr((-a + drift * variance) / scale) - drift * (a + distance)
        up = log_ndtr((-a - drift * variance) / scale) + drift * (a - distance)
        value += np.sign(signed) * (np.exp(down) + np.exp(up))
    return value


def passage(above, below, offset, variance, displacement=0.):
    """Probabilities of favorable first, adverse first and neither by the deadline."""
    above, below, offset, variance, displacement = [
        np.ravel(a).astype(float, copy=False)
        for a in np.broadcast_arrays(above, below, offset, variance, displacement)
    ]
    width = above + below
    if ((above <= 0) | (below <= 0) | (variance <= 0)).any():
        raise ValueError("Positive widths and variance are required")
    x = (below + offset) / width
    v = variance / width**2
    theta = displacement * width / variance
    interior = (x > 0) & (x < 1)
    upper = (x >= 1).astype(float)
    lower = (x <= 0).astype(float)
    small = interior & (v < .035)
    if small.any():
        z, t, mu = x[small], v[small], theta[small]
        lower[small] = image_flux(z, t, mu)
        upper[small] = image_flux(1 - z, t, -mu)
    regular = interior & ~small
    if regular.any():
        z, t, mu = x[regular], v[regular], theta[regular]
        p = z.copy()
        shifted = np.abs(mu) > 1e-8
        p[shifted] = np.expm1(-2 * mu[shifted] * z[shifted]) / np.expm1(-2 * mu[shifted])
        residual_hi, residual_lo = np.zeros(len(z)), np.zeros(len(z))
        for j in range(1, 25):
            k = j * np.pi
            f = 2 * k * np.sin(k * z) * np.exp(-.5 * (k*k + mu*mu) * t) / (k*k + mu*mu)
            residual_hi += f if j % 2 else -f
            residual_lo += f
        upper[regular] = p - np.exp(mu * (1 - z)) * residual_hi
        lower[regular] = 1 - p - np.exp(-mu * z) * residual_lo
    p = np.column_stack((upper, lower, 1 - upper - lower)).clip(0, 1)
    return p / p.sum(axis=1, keepdims=True)


def grid_reference(x, v, theta, n):
    """Independent absorbed nearest-neighbor chain from the discretized backward generator."""
    h = 1 / (n + 1)
    r_up = .5 / h**2 + theta / (2 * h)
    r_down = .5 / h**2 - theta / (2 * h)
    if min(r_up, r_down) <= 0:
        raise ValueError("The independent grid must be finer for this drift")
    i = np.arange(1, n + 1, dtype=float)
    log_ratio = np.log(r_down / r_up)
    q = i * h if abs(log_ratio) < 1e-14 else np.expm1(i * log_ratio) / np.expm1((n+1) * log_ratio)
    d = np.exp(.5 * i * log_ratio)
    diag = np.full(n, -r_up-r_down)
    off = np.full(n-1, np.sqrt(r_up*r_down))
    lam, eigen = eigh_tridiagonal(diag, off)
    targets = np.column_stack((q, 1-q))
    alive = d[:, None] * (eigen @ (np.exp(lam * v)[:, None] * (eigen.T @ (targets / d[:, None]))))
    absorbed = targets - alive
    known_at_edges = np.array([[0., 1.], [1., 0.]])
    grid = np.r_[0., i*h, 1.]
    probs = np.vstack((known_at_edges[0], absorbed, known_at_edges[1]))
    gains = np.array([np.interp(x, grid, probs[:, j]) for j in range(2)])
    return np.r_[gains, 1 - gains.sum()]


def audit():
    settings = (
        (.50, .40, 0.), (.20, .34, 0.), (.78, .05, 1.2), (.23, .08, -1.1),
        (.03, .0013, 3.2), (.965, .0014, -3.4), (.12, .033, .6), (.90, .035, -.6),
        (.15, .034999, 1.2), (.15, .035001, 1.2), (.006, .00010, 12.),
        (.40, 2., -.20), (.78, .012, 0.),
    )
    cases = []
    for x, v, mu in settings:
        exact = passage(1-x, x, 0., v, mu*v)[0]
        grid = grid_reference(x, v, mu, 799)
        coarse = grid_reference(x, v, mu, 399)
        error = float(np.max(np.abs(exact-grid)))
        assert error <= .0013, (x, v, mu, exact, grid, error)
        cases.append({"relative_start": x, "relative_variance": v, "relative_drift_per_variance": mu,
                      "closed": exact.tolist(), "grid_399": coarse.tolist(), "grid_799": grid.tolist(),
                      "max_abs_error": error})
    v = np.geomspace(1e-6, 8., 125)
    for start in (.02, .25, .50, .75, .98):
        for drift in (-1., 0., 1.):
            p = passage(1-start, start, 0, v, drift*v)
            mirrored = passage(start, 1-start, 0, v, -drift*v)[:, [1, 0, 2]]
            assert np.min(np.diff(p[:, :2], axis=0)) > -1e-12
            np.testing.assert_allclose(p, mirrored, atol=2e-13, rtol=0)
    np.testing.assert_array_equal(passage(6, 4, [-5, 7], 9), [[0., 1., 0.], [1., 0., 0.]])
    return {"cases": cases, "worst_error": max(row["max_abs_error"] for row in cases),
            "monotonicity_cases": 15, "boundary_and_reflection": "passed"}
