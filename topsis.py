"""Hand-written TOPSIS for an array of shape (profiles, alternatives, criteria)."""
import numpy as np

def topsis(x, weights, benefit, feasible):
    """Closeness per alternative; NaN where the alternative is infeasible."""
    x = np.where(feasible[:, :, None], x, 0.0).astype(float)
    norm = np.sqrt((x ** 2).sum(axis=1, keepdims=True))
    v = np.divide(x, norm, out=np.zeros_like(x), where=norm > 0) * np.asarray(weights)
    hi = np.where(feasible[:, :, None], v, -np.inf).max(axis=1, keepdims=True)
    lo = np.where(feasible[:, :, None], v, np.inf).min(axis=1, keepdims=True)
    empty = ~feasible.any(axis=1)
    hi[empty], lo[empty] = 0, 0
    best = np.where(benefit, hi, lo)
    worst = np.where(benefit, lo, hi)
    dp = np.sqrt(((v - best) ** 2).sum(axis=2))
    dm = np.sqrt(((v - worst) ** 2).sum(axis=2))
    c = np.divide(dm, dp + dm, out=np.ones_like(dm), where=(dp + dm) > 0)
    return np.where(feasible, c, np.nan)

def choose(c, security, duration):
    """Best index per profile (-1 if infeasible) and the number of tied profiles.
    Ties: higher security score, then shorter total duration."""
    top = np.where(np.isnan(c), -np.inf, c)
    cand = np.isfinite(top) & (top >= top.max(axis=1, keepdims=True) - 1e-12)
    ties = int((cand.sum(axis=1) > 1).sum())
    sec = np.where(cand, security, -np.inf)
    cand &= sec == sec.max(axis=1, keepdims=True)
    pick = np.where(cand, duration, np.inf).argmin(axis=1)
    return np.where(cand.any(axis=1), pick, -1), ties

def self_test():
    """Worked example in Table A4 of the guide."""
    x = np.array([[[10, 4, .75], [5, 2, .25], [8, 3, .6875]]])
    c = topsis(x, [.3, .2, .5], np.array([False, False, True]), np.ones((1, 3), bool))
    print("Table A4 closeness:", np.round(c[0], 4))
    assert np.allclose(np.round(c[0], 4), [.6439, .3561, .7278]), "Table A4 test FAILED"
    assert c[0].argmax() == 2
    print("Table A4 test PASSED")
