"""Brazilian case, 24 monthly stages and 20 nodes per stage (small enough to converge); the
variants of brazil50 (discounted with its DISCOUNT_FACTOR) with other iteration counts."""
from cases import brazil50

T, K = 24, 20


def build_problem(lib):
    case = brazil50._case()
    case.DecisionProblem, case.rand = lib.DecisionProblem, lib.rand
    return case.build_problem(num_stages=T)


def build_lattice(fs):
    case = brazil50._case()
    return case.build_lattice(case.build_process(num_stages=T), nodes_per_stage=K, seed=1, num_stages=T,
                              lattice_paths=30000)


def variants():
    return brazil50.variants(neutral_iterations=600, cvar_iterations=600, interval=20)
