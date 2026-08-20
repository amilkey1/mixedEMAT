#!/usr/bin/env python3
"""
Average the round-trip pair count logged in a BEAST trace file (e.g.
validation.log from validation_single_branch.xml) after burn-in, and compare
against the JC69 theoretical expectation.

Note: claude written so be careful

usage:  python3 analyze_validation_log.py --log-file validation.log --mu 1.0 --t 1.0 --restricted
"""

import argparse
import numpy as np

from jc_round_trip_expectation import jc69_expected_round_trip_pairs, simulate_restricted_expected_pairs


def load_trace(path):
    with open(path) as f:
        lines = [line for line in f if not line.startswith("#") and line.strip()]
    header = lines[0].rstrip("\n").split("\t")
    data = np.array([[float(x) for x in line.rstrip("\n").split("\t")] for line in lines[1:]])
    return header, data


def find_column(header, name_hint):
    matches = [i for i, h in enumerate(header) if name_hint in h]
    if not matches:
        raise ValueError(f"no column containing '{name_hint}' found in header: {header}")
    if len(matches) > 1:
        raise ValueError(f"multiple columns match '{name_hint}': {[header[i] for i in matches]}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", default="validation.log")
    parser.add_argument("--column", default="roundTripPairs", help="substring identifying the trace column")
    parser.add_argument("--burnin", type=float, default=0.1, help="fraction of samples to discard as burn-in")
    parser.add_argument("--mu", type=float, default=1.0, help="JC69 rate used in the analysis")
    parser.add_argument("--t", type=float, default=1.0, help="branch length under test")
    parser.add_argument("--restricted", action="store_true",
                         help="compare against E[pairs | return, fully nested-decomposable] instead of the "
                              "unrestricted CTMC bridge value -- the correct target, since "
                              "MutationClassOperator/MutationBranchOperator can only ever build nested pairs "
                              "and can't reach true multi-state rotations")
    parser.add_argument("--n-sim", type=int, default=2_000_000,
                         help="number of simulated paths for --restricted (default 2,000,000)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for --restricted")
    args = parser.parse_args()

    header, data = load_trace(args.log_file)
    col = find_column(header, args.column)

    n = data.shape[0]
    start = int(n * args.burnin)
    samples = data[start:, col]

    mean = samples.mean()
    stderr = samples.std(ddof=1) / np.sqrt(len(samples))

    if args.restricted:
        expected, frac_reachable = simulate_restricted_expected_pairs(
            args.mu, args.t, n_sim=args.n_sim, seed=args.seed)
        label = "theoretical (restricted, nested-decomposable)"
    else:
        expected = jc69_expected_round_trip_pairs(args.mu, args.t)
        label = "theoretical (JC69, unrestricted)"

    print(f"trace file: {args.log_file}  column: {header[col]}")
    print(f"samples used: {len(samples)} (of {n}, burnin={args.burnin})")
    print(f"empirical mean     = {mean:.6f} +/- {stderr:.6f}  (naive SE, ignores MCMC autocorrelation)")
    print(f"{label} = {expected:.6f}   (mu={args.mu}, t={args.t})")
    if args.restricted:
        print(f"  (fraction of returning paths that are fully nested-decomposable: {frac_reachable:.6f})")
    print(f"difference         = {mean - expected:.6f}  ({(mean - expected) / stderr:.2f} naive SE)")


if __name__ == "__main__":
    main()
