# SOS-II

Developed by Doddy Prayogo

Python code of SOS-II, the revised symbiotic organisms search, and of the original SOS (Cheng and Prayogo, 2014). SOS-II is described in the paper *Symbiotic organisms search revisited: center bias, a revised algorithm, and its performance on structural design problems* (Doddy Prayogo and Min-Yuan Cheng).

SOS-II keeps the three phases of SOS and has no algorithm-specific parameter. Mutualism uses a benefit factor of 1, commensalism uses one random number in [-1, 1] for all dimensions, and the third phase runs succession with a probability equal to the used fraction of the budget, otherwise parasitism within the range of the ecosystem.

## Installation

Only NumPy is required.

```bash
pip install numpy
```

## Usage

```python
import numpy as np
from sos_ii import sos_ii

def f(x):
    return np.sum((x - 3.0) ** 2)

r = sos_ii(f, lb=[-10] * 10, ub=[10] * 10, max_fe=20000, seed=1)
print(r['best_f'], r['best_x'])
```

`sos_ii(func, lb, ub, max_fe, dim=None, eco_size=50, seed=None, grid=None)` minimizes `func` on the box `[lb, ub]` and stops after exactly `max_fe` function evaluations. When `lb` and `ub` are scalars, give `dim`. The result is a dictionary with `best_f`, `best_x`, `fe`, and `curve`, the best value after each number of evaluations in `grid`. `sos` in `sos.py` has the same arguments and output.

For constrained problems, return `feasibility(f, violation)` from the objective, where `violation` is the sum of the constraint violations. A feasible design then always ranks above an infeasible one, as in the feasibility rules of Deb (2000). Discrete variables can be searched as continuous variables and rounded inside the objective.

## Examples

| File | Problem |
|---|---|
| `examples/example_function.py` | Shifted Rastrigin function, 30 dimensions, SOS and SOS-II |
| `examples/example_pressure_vessel.py` | Pressure vessel design with four constraints |
| `examples/example_truss25.py` | 25-bar space truss with stress and displacement constraints, using the truss solver in `examples/truss.py` |

```bash
python examples/example_truss25.py
```

## Citation

If you use SOS-II, please cite:

Prayogo D, Cheng MY. Symbiotic organisms search revisited: center bias, a revised algorithm, and its performance on structural design problems. Manuscript submitted for publication; 2026.

If you use the original SOS, please also cite:

Cheng MY, Prayogo D. Symbiotic organisms search: a new metaheuristic optimization algorithm. Comput Struct 2014;139:98–112.

## License

MIT License. See the LICENSE file.
