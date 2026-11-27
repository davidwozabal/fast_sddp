"""Brazilian 4-region hydrothermal case (fast-sddp repo, cases/brazil), 120 monthly stages, 50 nodes.

The model (MSPPy's formulation and data, cases/brazil/data) and the lattice come from the case
module of the fast-sddp repository: BRAZIL_CASE_DIR (default <repository>/cases/brazil).
build_problem(lib) builds it with the DecisionProblem and rand of the fast_sddp module lib.

Discounted like the case: every variant's "fast" options carry discount_factor = DISCOUNT_FACTOR
(MSPPy's monthly 0.9906, case.DISCOUNT_FACTOR), and the other runners read it from there."""
import os
import sys
CASE_DIR = os.environ.get("BRAZIL_CASE_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "cases", "brazil")
T, K = 120, 50
# case.DISCOUNT_FACTOR as a literal, so that variants() does not import the case
# (tests/python/test_brazil_case.py checks that the two agree).
DISCOUNT_FACTOR = 0.9906


def _case():
    if CASE_DIR not in sys.path:
        sys.path.insert(0, CASE_DIR)
    import case
    return case


def build_problem(lib):
    case = _case()
    case.DecisionProblem, case.rand = lib.DecisionProblem, lib.rand
    return case.build_problem(num_stages=T)


def build_lattice(fs):
    case = _case()
    return case.build_lattice(case.build_process(num_stages=T), nodes_per_stage=K, seed=1, num_stages=T,
                              lattice_paths=30000)


def with_nodes(k):
    """This case with k nodes per stage instead of K, as the case named brazil50_k<k>
    (harness/common.py, load_case): the same problem, variants and lattice construction."""
    import types

    def build_lattice_k(fs):
        case = _case()
        return case.build_lattice(case.build_process(num_stages=T), nodes_per_stage=k, seed=1, num_stages=T,
                                  lattice_paths=30000)
    return types.SimpleNamespace(T=T, K=k, DISCOUNT_FACTOR=DISCOUNT_FACTOR, build_problem=build_problem,
                                 build_lattice=build_lattice_k, variants=variants)


def variants(neutral_iterations=300, cvar_iterations=200, interval=10):
    """The risk-neutral and the nested-CVaR variant, both discounted with DISCOUNT_FACTOR (the
    iteration counts and the logging interval are those of brazil50; brazil_small passes its own)."""
    disc = {"discount_factor": DISCOUNT_FACTOR}
    return {
        "neutral": {"iterations": neutral_iterations, "interval": interval, "fast": dict(disc)},
        "cvar": {"iterations": cvar_iterations, "interval": interval,
                 "fast": dict(disc, risk_measure="nested_cvar", cvar_alpha=0.1, cvar_lambda=0.25)},
    }
