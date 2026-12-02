# Example 3: 25-bar space truss, 8 area groups, two load cases, stress and displacement limits (in, kips, ksi, lb).
# Developed by Doddy Prayogo
import os, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, '..')); sys.path.insert(0, here)
from sos_ii import sos_ii, feasibility
from truss import Truss

nodes = [(-37.5, 0, 200), (37.5, 0, 200), (-37.5, 37.5, 100), (37.5, 37.5, 100), (37.5, -37.5, 100),
         (-37.5, -37.5, 100), (-100, 100, 0), (100, 100, 0), (100, -100, 0), (-100, -100, 0)]
members = [(1, 2), (1, 4), (2, 3), (1, 5), (2, 6), (2, 4), (2, 5), (1, 3), (1, 6), (3, 6), (4, 5), (3, 4), (5, 6),
           (3, 10), (6, 7), (4, 9), (5, 8), (4, 7), (3, 8), (5, 10), (6, 9), (6, 10), (3, 7), (4, 8), (5, 9)]
members = [(a - 1, b - 1) for a, b in members]
group = np.array([0] + [1] * 4 + [2] * 4 + [3] * 2 + [4] * 2 + [5] * 4 + [6] * 4 + [7] * 4)
truss = Truss(nodes, members, fixed=[6, 7, 8, 9],
              loads=[[(0, 1.0, 10.0, -5.0), (1, 0.0, 10.0, -5.0), (2, 0.5, 0, 0), (5, 0.5, 0, 0)],
                     [(0, 0, 20.0, -5.0), (1, 0, -20.0, -5.0)]], E=1e4, rho=0.1)
s_comp = np.array([35.092, 11.590, 17.305, 35.092, 35.092, 6.759, 6.959, 11.082])[group]   # compression limits
s_tens, d_max = 40.0, 0.35


def weight(x):
    A = np.asarray(x)[group]
    s, U = truss.analyze(A)
    v = (np.sum(np.maximum(0, -s / s_comp - 1) * (s < 0)) + np.sum(np.maximum(0, s / s_tens - 1) * (s > 0))
         + np.sum(np.maximum(0, np.abs(U) / d_max - 1)))
    return feasibility(truss.weight(A), v)


r = sos_ii(weight, lb=0.01, ub=3.4, dim=8, max_fe=20000, seed=1)
print(f"best weight = {r['best_f']:.3f} lb (best known 545.16)")
print('areas (in2) =', np.round(r['best_x'], 4))
