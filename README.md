# Steiner Tree Optimisation

Python project for solving the Euclidean Steiner Minimum Tree problem for small 2D point sets. The current solver is designed for `2 <= n <= 7` terminals and combines full-topology enumeration with continuous optimization of Steiner point positions.

## What the project does

- generates all full Steiner topologies for a given number of terminals,
- optimizes Steiner point positions with multi-start numerical optimization,
- compares the best Steiner solution against a minimum spanning tree (MST),
- supports sequential and multiprocessing execution paths,
- includes tests for known geometric cases such as triangles, squares, and small random instances.

## Repository structure

```text
.
├── steiner_tree/
│   ├── steiner/
│   │   ├── __init__.py
│   │   ├── geometry.py
│   │   ├── optimizer.py
│   │   ├── solver.py
│   │   ├── topology.py
│   │   └── types.py
│   ├── examples/
│   │   └── demo.py
│   ├── tests/
│   └── requirements.txt
└── steiner_tree_plan.md
```

## Algorithm overview

The solver follows this workflow:

1. Build the MST for the input terminals as a baseline.
2. Enumerate all full Steiner topologies for the given number of terminals.
3. Optimize Steiner point coordinates for each topology.
4. Return the shortest valid result, falling back to the MST when needed.

The topology counts grow quickly but remain manageable for the current target range:

| Terminals | Full topologies |
| --- | ---: |
| 3 | 1 |
| 4 | 3 |
| 5 | 15 |
| 6 | 105 |
| 7 | 945 |

## Requirements

- Python 3.11+ recommended
- `numpy`
- `scipy`
- `pytest`

Install dependencies from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r steiner_tree/requirements.txt
```

## Running tests

Because the Python package currently lives under `steiner_tree/`, the simplest way to run the tests is from that directory:

```bash
cd steiner_tree
python -m pytest
```

## Quick usage

Run Python from inside `steiner_tree/`:

```python
from steiner.solver import solve_steiner_tree

cities = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
result = solve_steiner_tree(cities, n_restarts=5, max_workers=1, seed=42)

print(result.summary())
print(result.best_tree.total_length)
```

You can also compare the Steiner solution against several baselines:

```python
from steiner.solver import compare_methods

comparison = compare_methods([(0, 0), (1, 0), (1, 1), (0, 1)], seed=42)
print(comparison)
```

## Notes about the current layout

- The repository is ready for Git initialization and GitHub publishing with the new root-level `.gitignore` and this README.
- The Python code is not yet packaged with a root `pyproject.toml` or `setup.py`, so commands should currently be run from `steiner_tree/`.
- In restricted sandbox environments, the multiprocessing test path may fail because `ProcessPoolExecutor` depends on OS semaphore support.
- `examples/demo.py` exists as a placeholder and can be expanded later into a runnable demo script.

## Suggested next GitHub steps

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```
