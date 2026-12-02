# SOS-II: symbiotic organisms search, revised version.
# Developed by Doddy Prayogo
import numpy as np

BIG = 1e9


class Budget(Exception):
    pass


class Counter:
    """Counts function evaluations, keeps the best solution, and stops at max_fe."""

    def __init__(self, func, max_fe, grid):
        self.func, self.max_fe, self.grid = func, int(max_fe), np.asarray(grid)
        self.fe, self.best_f, self.best_x = 0, np.inf, None
        self.curve = np.full(len(self.grid), np.nan)
        self.k = 0

    def __call__(self, x):
        if self.fe >= self.max_fe:
            raise Budget
        f = float(self.func(x))
        if np.isnan(f):
            f = np.inf
        self.fe += 1
        if f < self.best_f:
            self.best_f, self.best_x = f, np.array(x, float)
        while self.k < len(self.grid) and self.fe >= self.grid[self.k]:
            self.curve[self.k] = self.best_f
            self.k += 1
        return f

    def result(self):
        self.curve[self.k:] = self.best_f
        return {'best_f': self.best_f, 'best_x': self.best_x, 'curve': self.curve.copy(), 'fe': self.fe}


def feasibility(f, violation):
    """Feasibility rules of Deb (2000) as one value: f if feasible, otherwise BIG + violation."""
    return f if violation <= 0 else BIG + violation


def bounds(lb, ub, dim):
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    if dim is None:
        if lb.ndim == 0 and ub.ndim == 0:
            raise ValueError('give dim when lb and ub are scalars')
        dim = max(lb.size, ub.size)
    return np.broadcast_to(lb, (dim,)).copy(), np.broadcast_to(ub, (dim,)).copy(), dim


def sos_ii(func, lb, ub, max_fe, dim=None, eco_size=50, seed=None, grid=None):
    """Minimizes func(x) on [lb, ub] with max_fe function evaluations.
    Returns dict(best_f, best_x, curve, fe); curve[k] is the best value after grid[k] evaluations."""
    rng = np.random.default_rng(seed)
    lb, ub, dim = bounds(lb, ub, dim)
    ev = Counter(func, max_fe, [max_fe] if grid is None else grid)
    n = eco_size

    def partner(i):
        j = rng.integers(n - 1)
        return j + 1 if j >= i else j

    def mutualism(i, eco, fit, best):
        # benefit factor 1
        j = partner(i)
        mv = (eco[i] + eco[j]) / 2
        ni = np.clip(eco[i] + rng.random(dim) * (best - mv), lb, ub)
        nj = np.clip(eco[j] + rng.random(dim) * (best - mv), lb, ub)
        fi, fj = ev(ni), ev(nj)
        if fi < fit[i]:
            eco[i], fit[i] = ni, fi
        if fj < fit[j]:
            eco[j], fit[j] = nj, fj

    def commensalism(i, eco, fit, best):
        # one random number in [-1, 1] for all dimensions
        j = partner(i)
        ni = np.clip(eco[i] + (rng.random() * 2 - 1) * (best - eco[j]), lb, ub)
        fi = ev(ni)
        if fi < fit[i]:
            eco[i], fit[i] = ni, fi

    def parasitism_or_succession(i, eco, fit, best):
        # succession with probability FE/MaxFE: a sample around the best organism replaces the worst one
        if rng.random() < ev.fe / max_fe:
            g = rng.standard_normal(n)
            y = np.clip(best + (g @ (eco - eco.mean(axis=0))) / np.sqrt(n), lb, ub)
            fy = ev(y)
            w = int(np.argmax(fit))
            if fy < fit[w]:
                eco[w], fit[w] = y, fy
            return
        # parasitism: re-sampled dimensions drawn from the range of the ecosystem
        j = partner(i)
        par = eco[i].copy()
        k = max(1, int(np.ceil(rng.random() * dim)))
        pick = rng.permutation(dim)[:k]
        lo, hi = eco[:, pick].min(axis=0), eco[:, pick].max(axis=0)
        par[pick] = lo + rng.random(k) * (hi - lo)
        fp = ev(par)
        if fp < fit[j]:
            eco[j], fit[j] = par, fp

    try:
        eco = lb + rng.random((n, dim)) * (ub - lb)
        fit = np.array([ev(eco[i]) for i in range(n)])
        while True:
            for i in range(n):
                best = eco[np.argmin(fit)].copy()
                mutualism(i, eco, fit, best)
                commensalism(i, eco, fit, best)
                parasitism_or_succession(i, eco, fit, best)
    except Budget:
        pass
    return ev.result()
