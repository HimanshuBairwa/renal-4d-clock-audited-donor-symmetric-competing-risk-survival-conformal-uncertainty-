import numpy as np


def bernoulli_rows(jacobian, probability):
    j, p = np.asarray(jacobian), np.asarray(probability)
    if j.ndim != 2 or p.shape != (len(j),) or not len(j) or np.any((p < 0) | (p > 1)):
        raise ValueError("Jacobian and probabilities must align")
    return j*np.sqrt(p*(1-p)/len(p))[:, None]


class GGN:
    def __init__(self, rows, damping):
        b = np.asarray(rows, dtype=float)
        if b.ndim != 2 or not np.isfinite(b).all() or not np.isfinite(damping) or damping <= 0:
            raise ValueError("GGN needs finite rows and positive damping")
        _, self.s, self.v = np.linalg.svd(b, full_matrices=False)
        self.damping = float(damping)

    def _pieces(self, g):
        g = np.asarray(g, dtype=float)
        c = g @ self.v.T
        return c, g - c @ self.v

    def solve(self, g):
        c, rem = self._pieces(g)
        return rem / self.damping + (c / (self.damping + self.s**2)) @ self.v

    def support(self, gradient, epsilon):
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("Rashomon tolerance must be finite and nonnegative")
        c, rem = self._pieces(gradient)
        quad = np.sum(rem**2) / self.damping + np.sum(c**2 / (self.damping + self.s**2))
        if quad == 0 or epsilon == 0:
            return 0., np.zeros_like(gradient, dtype=float)
        return float(np.sqrt(2*epsilon*quad)), np.sqrt(2*epsilon/quad)*self.solve(gradient)

    def image(self, gradients):
        c, r = self._pieces(gradients)
        return (r @ r.T) / self.damping + (c / (self.damping + self.s**2)) @ c.T


def shrinkage(gram, features):
    k = np.asarray(gram, dtype=float)
    n = len(k)
    mu = np.trace(k) / (n*features)
    covariance_norm2 = np.sum(k*k)/(n*n)
    delta = covariance_norm2 - features*mu*mu
    beta = ((np.diag(k)**2).sum() - n*covariance_norm2)/(n*n)
    return float(np.clip(beta/delta, 0., 1.) if delta > 0 else 0.), float(mu)
