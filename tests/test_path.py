"""The recorded iterates of both LP methods."""

import numpy as np

from opt_solver import LPProblem, solve_lp_ipm, solve_lp_simplex
from opt_solver.problems import afiro


def polygon(sign: float = 1.0) -> LPProblem:
    return LPProblem(
        c=np.array([3.0, 2.0]),
        A=np.array([[1.0, 2.0], [2.0, 1.0], [-1.0, -1.0]]),
        b=np.array([14.0, 16.0, -4.0 * sign]),
        row_sense=["<=", "<=", "<="],
        lb=np.zeros(2),
        ub=np.full(2, np.inf),
        sense="max",
    )


def test_history_is_off_by_default() -> None:
    for solve in (solve_lp_simplex, solve_lp_ipm):
        solution = solve(polygon())
        assert solution.path == []
        assert solution.history == []


def test_history_does_not_change_the_result() -> None:
    for solve in (solve_lp_simplex, solve_lp_ipm):
        plain = solve(afiro())
        recorded = solve(afiro(), store_history=True)
        assert recorded.objective == plain.objective
        assert recorded.iterations == plain.iterations
        np.testing.assert_array_equal(recorded.x, plain.x)


def test_simplex_path_ends_at_the_solution() -> None:
    problem = polygon()
    solution = solve_lp_simplex(problem, store_history=True)
    assert len(solution.path) == len(solution.history)
    np.testing.assert_allclose(solution.path[-1], solution.x)
    np.testing.assert_allclose(solution.path[0], np.zeros(2))

    phase_two = [i for i, entry in enumerate(solution.history) if entry["phase"] == 2.0]
    objectives = [solution.history[i]["objective"] for i in phase_two]
    assert all(b >= a - 1e-9 for a, b in zip(objectives, objectives[1:], strict=False))
    for i in phase_two:
        assert np.all(problem.A @ solution.path[i] <= problem.b + 1e-9)


def test_simplex_path_of_an_infeasible_problem_stays_in_phase_one() -> None:
    problem = polygon(sign=20.0)
    solution = solve_lp_simplex(problem, store_history=True)
    assert solution.status == "infeasible"
    assert solution.path
    assert {entry["phase"] for entry in solution.history} == {1.0}


def test_interior_point_path_ends_at_the_solution() -> None:
    solution = solve_lp_ipm(polygon(), store_history=True)
    assert len(solution.path) == len(solution.history)
    np.testing.assert_allclose(solution.path[-1], solution.x)
    assert np.all(solution.path[-1] > 0.0)
