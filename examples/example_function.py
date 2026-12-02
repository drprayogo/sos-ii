# Example 1: shifted Rastrigin function in 30 dimensions, minimum 0 at x = o.
# Developed by Doddy Prayogo
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sos import sos
from sos_ii import sos_ii


o = np.random.default_rng(0).uniform(-4, 4, 30)


def rastrigin(x):
    z = x - o
    return 10 * len(z) + np.sum(z**2 - 10 * np.cos(2 * np.pi * z))


for name, alg in [('SOS', sos), ('SOS-II', sos_ii)]:
    r = alg(rastrigin, lb=[-5.12] * 30, ub=[5.12] * 30, max_fe=150000, seed=1)
    print(f"{name:7s} best f = {r['best_f']:.4g}")
