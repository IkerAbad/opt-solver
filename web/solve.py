"""Glue between the page and opt_solver. Runs inside Pyodide."""

import json

import numpy as np

from opt_solver import LPProblem, Solution, solve_lp_ipm, solve_lp_simplex


def _report(solution: Solution) -> dict:
    optimal = solution.status == "optimal"
    return {
        "status": solution.status,
        "iterations": solution.iterations,
        "objective": solution.objective if optimal else None,
        "x": solution.x.tolist() if optimal else None,
        "path": [point.tolist() for point in solution.path],
        "phases": [int(entry["phase"]) for entry in solution.history if "phase" in entry],
        "mu": [entry["mu"] for entry in solution.history if "mu" in entry],
    }


def solve(request: str) -> str:
    """Maximize c @ x subject to A @ x <= b and x >= 0 with both methods."""
    data = json.loads(request)
    problem = LPProblem(
        c=np.array(data["c"]),
        A=np.array(data["A"], dtype=np.float64).reshape(-1, 2),
        b=np.array(data["b"]),
        row_sense=["<="] * len(data["b"]),
        lb=np.zeros(2),
        ub=np.full(2, np.inf),
        sense="max",
    )
    return json.dumps(
        {
            "simplex": _report(solve_lp_simplex(problem, store_history=True)),
            "ipm": _report(solve_lp_ipm(problem, store_history=True)),
        }
    )
