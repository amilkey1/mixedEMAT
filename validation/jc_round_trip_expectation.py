#!/usr/bin/env python3
"""
Expected number of mutations (and round-trip pairs) on a branch of a given
length under Jukes-Cantor, conditional on the site's state being the same at
both ends of the branch (i.e. no net substitution).

Closed form derived from the fact that JC69's exit rate is state-independent,
so jump *times* are a rate-mu Poisson process independent of where jumps go:

    E[#mutations | same state, branch length t] =
        mu*t*(1 - exp(-4*mu*t/3)) / (1 + 3*exp(-4*mu*t/3))

Round-trip pairs = mutations / 2, since mixedEMAT's operators only ever
add/remove mutations in matched self-cancelling X->Y->X pairs.

M(t) is matrix of expected jump counts weighted by endpoint (not a conditional expectation)

Caveat: the closed form above counts ALL CTMC bridge paths that return to the
start state, including genuine multi-state "rotations" (e.g. A->B->C->D->A)
that cannot be built out of nested X->Y->X pairs. MutationClassOperator/
MutationBranchOperator can only ever add/remove matched pairs, so those
rotation paths are structurally unreachable by the MCMC. Use --restricted to
get the Monte Carlo estimate of E[pairs | return, fully nested-decomposable],
which is the correct target to validate the current operators against.

Usage: python3 jc_round_trip_expectation.py --mu <rate> --t <branch length> [--verify] [--restricted]
"""

## note this was claude generated so be careful

import argparse
import numpy as np


def jc69_expected_mutations_given_same_state(mu: float, t: float) -> float:
    e = np.exp(-4.0 * mu * t / 3.0)
    return mu * t * (1.0 - e) / (1.0 + 3.0 * e)


def jc69_expected_round_trip_pairs(mu: float, t: float) -> float:
    return jc69_expected_mutations_given_same_state(mu, t) / 2.0


def jc69_Pii(mu: float, t: float) -> float:
    return 0.25 + 0.75 * np.exp(-4.0 * mu * t / 3.0)


def verify_via_block_matrix(mu: float, t: float) -> float:
    """Independent cross-check using the general (model-agnostic) block-matrix
    method: exp(t * [[Q, Q0], [0, Q]]) gives P(t) and M(t) in one shot."""
    from scipy.linalg import expm

    Q = np.full((4, 4), mu / 3.0)
    np.fill_diagonal(Q, -mu)
    Q0 = Q.copy()
    np.fill_diagonal(Q0, 0.0)

    block = np.zeros((8, 8))
    block[:4, :4] = Q
    block[:4, 4:] = Q0
    block[4:, 4:] = Q

    E = expm(t * block)
    P = E[:4, :4]
    M = E[:4, 4:]
    return M[0, 0] / P[0, 0]


def decompose_pairs(path, start_state):
    """Stack-based nested-pair decomposition, matching
    MutationMoveController.addNonOverlappingPairs. Returns (num_pairs,
    fully_decomposed) where fully_decomposed means every jump in `path`
    belongs to some nested X->Y->X pair (nothing left un-cancelled)."""
    stack_states = [start_state]
    stack_idx = [-1]
    pairs = 0
    for i, to in enumerate(path):
        if len(stack_states) >= 2 and stack_states[-2] == to:
            stack_states.pop()
            stack_idx.pop()
            pairs += 1
        else:
            stack_states.append(to)
            stack_idx.append(i)
    fully_decomposed = (len(stack_states) == 1)
    return pairs, fully_decomposed


def simulate_restricted_expected_pairs(mu: float, t: float, n_sim: int = 2_000_000, seed: int = 0):
    """Monte Carlo estimate of E[# round-trip pairs | branch returns to start
    state AND the path is fully nested-pair-decomposable] -- i.e. the subset
    of CTMC bridge histories MutationClassOperator/MutationBranchOperator can
    actually construct. Returns (estimate, fraction_of_returns_reachable)."""
    rng = np.random.default_rng(seed)
    count_return = 0
    count_reachable = 0
    sum_pairs_reachable = 0

    for _ in range(n_sim):
        state = 0
        time = 0.0
        path = []
        while True:
            time += rng.exponential(1.0 / mu)
            if time >= t:
                break
            choices = [s for s in range(4) if s != state]
            state = choices[rng.integers(0, 3)]
            path.append(state)
        if state == 0:
            count_return += 1
            pairs, fully = decompose_pairs(path, 0)
            if fully:
                count_reachable += 1
                sum_pairs_reachable += pairs

    fraction_reachable = count_reachable / count_return
    estimate = sum_pairs_reachable / count_reachable
    return estimate, fraction_reachable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mu", type=float, required=True, help="JC69 mutation rate")
    parser.add_argument("--t", type=float, required=True, help="branch length")
    parser.add_argument("--verify", action="store_true",
                         help="cross-check the closed form against the general block-matrix method")
    parser.add_argument("--restricted", action="store_true",
                         help="Monte Carlo estimate restricted to fully nested-pair-decomposable paths "
                              "(the space MutationClassOperator/MutationBranchOperator can actually reach)")
    parser.add_argument("--n-sim", type=int, default=2_000_000,
                         help="number of simulated paths for --restricted (default 2,000,000)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for --restricted")
    args = parser.parse_args()

    mutations = jc69_expected_mutations_given_same_state(args.mu, args.t)
    pairs = mutations / 2.0
    pii = jc69_Pii(args.mu, args.t)

    print(f"mu = {args.mu}, t = {args.t}")
    print(f"P(same state at both ends)        = {pii:.6f}")
    print(f"E[# mutations | same state]       = {mutations:.6f}")
    print(f"E[# round-trip pairs | same state] = {pairs:.6f}  (unrestricted CTMC bridge)")

    if args.verify:
        check = verify_via_block_matrix(args.mu, args.t)
        print(f"\n[verify] block-matrix method       = {check:.6f}  (diff = {abs(check - mutations):.2e})")

    if args.restricted:
        restricted, frac_reachable = simulate_restricted_expected_pairs(
            args.mu, args.t, n_sim=args.n_sim, seed=args.seed)
        print(f"\n[restricted] fraction of returning paths that are fully nested-decomposable = {frac_reachable:.6f}")
        print(f"[restricted] E[# round-trip pairs | return, fully nested-decomposable]        = {restricted:.6f}")
        print("             (this is the correct target to validate against MutationClassOperator/"
              "MutationBranchOperator's sampled mean)")


if __name__ == "__main__":
    main()
