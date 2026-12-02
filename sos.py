# Original symbiotic organisms search (Cheng and Prayogo, 2014).
# Developed by Doddy Prayogo
import numpy as np
from sos_ii import Counter, Budget, bounds


def sos(func, lb, ub, max_fe, dim=None, eco_size=50, seed=None, grid=None):
    """Minimizes func(x) on [lb, ub] with max_fe function evaluations; same output as sos_ii."""
    rng = np.random.default_rng(seed)
    lb, ub, dim = bounds(lb, ub, dim)
    ev = Counter(func, max_fe, [max_fe] if grid is None else grid)
    n = eco_size

    def partner(i):
        j = rng.integers(n - 1)
        return j + 1 if j >= i else j

    try:
        eco = lb + rng.random((n, dim)) * (ub - lb)
        fit = np.array([ev(eco[i]) for i in range(n)])
        while True:
            for i in range(n):
                best = eco[np.argmin(fit)].copy()
                # mutualism, benefit factor 1 or 2 at random
                j = partner(i)
                mv = (eco[i] + eco[j]) / 2
                bf1, bf2 = 1 + int(rng.random() >= 0.5), 1 + int(rng.random() >= 0.5)
                ni = np.clip(eco[i] + rng.random(dim) * (best - bf1 * mv), lb, ub)
                nj = np.clip(eco[j] + rng.random(dim) * (best - bf2 * mv), lb, ub)
                fi = ev(ni)
                fj = ev(nj)
                if fi < fit[i]:
                    eco[i], fit[i] = ni, fi
                if fj < fit[j]:
                    eco[j], fit[j] = nj, fj
                # commensalism, one random number in [-1, 1] per dimension
                j = partner(i)
                ni = np.clip(eco[i] + (rng.random(dim) * 2 - 1) * (best - eco[j]), lb, ub)
                fi = ev(ni)
                if fi < fit[i]:
                    eco[i], fit[i] = ni, fi
                # parasitism, random dimensions re-sampled in [lb, ub]
                j = partner(i)
                par = eco[i].copy()
                k = max(1, int(np.ceil(rng.random() * dim)))
                pick = rng.permutation(dim)[:k]
                par[pick] = lb[pick] + rng.random(k) * (ub[pick] - lb[pick])
                fp = ev(par)
                if fp < fit[j]:
                    eco[j], fit[j] = par, fp
    except Budget:
        pass
    return ev.result()
