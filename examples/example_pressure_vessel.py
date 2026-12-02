# Example 2: pressure vessel design, four constraints handled by the feasibility rules of Deb (2000).
# Developed by Doddy Prayogo
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sos_ii import sos_ii, feasibility


def pressure_vessel(x):
    Ts, Th = np.round(np.asarray(x[:2]) / 0.0625) * 0.0625    # thicknesses in multiples of 0.0625 in
    R, L = x[2], x[3]
    cost = 0.6224 * Ts * R * L + 1.7781 * Th * R**2 + 3.1661 * Ts**2 * L + 19.84 * Ts**2 * R
    g = [-Ts + 0.0193 * R, -Th + 0.00954 * R,
         (-np.pi * R**2 * L - 4 / 3 * np.pi * R**3 + 1296000) / 1296000, L / 240 - 1]
    return feasibility(cost, sum(max(0.0, gi) for gi in g))


r = sos_ii(pressure_vessel, lb=[0.0625, 0.0625, 10, 10], ub=[6.1875, 6.1875, 200, 200], max_fe=20000, seed=1)
print(f"best cost = {r['best_f']:.3f} (best known 6059.714)")
print('design   =', np.round(r['best_x'], 4))
