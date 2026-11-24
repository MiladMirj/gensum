# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Compatibility layer for the legacy OR-Tools knapsack API used by the original repositories.

from __future__ import annotations

import sys
import types


def install() -> bool:
    legacy = "ortools.algorithms.pywrapknapsack_solver"
    if legacy in sys.modules:
        return True
    try:
        from ortools.algorithms.python import knapsack_solver as modern
    except ImportError:
        return False

    class KnapsackSolver:
        KNAPSACK_DYNAMIC_PROGRAMMING_SOLVER = modern.SolverType.KNAPSACK_DYNAMIC_PROGRAMMING_SOLVER
        KNAPSACK_MULTIDIMENSION_BRANCH_AND_BOUND_SOLVER = (
            modern.SolverType.KNAPSACK_MULTIDIMENSION_BRANCH_AND_BOUND_SOLVER
        )

        def __init__(self, solver_type, name: str = "") -> None:
            self._solver = modern.KnapsackSolver(solver_type, name)

        def Init(self, profits, weights, capacities) -> None:
            self._solver.init(list(profits), [list(w) for w in weights], list(capacities))

        def Solve(self):
            return self._solver.solve()

        def BestSolutionContains(self, index: int) -> bool:
            return self._solver.best_solution_contains(index)

    module = types.ModuleType(legacy)
    module.KnapsackSolver = KnapsackSolver
    sys.modules[legacy] = module
    import ortools.algorithms as _alg
    setattr(_alg, "pywrapknapsack_solver", module)
    return True
