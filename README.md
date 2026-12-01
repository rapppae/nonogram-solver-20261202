# Nonogram Solver

[![Bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/rank/rapppae/nonogram-solver-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/reward/rapppae/nonogram-solver-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Solver for [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) ($150).

## How it works

- Exact line solving: forward/backward dynamic programming over block
  placements, with prefix sums for O(1) emptiness tests, propagated to a
  fixed point over dirty rows/columns only.
- Depth-first search when line solving stalls: branches on the most
  constrained line (fewest unknown cells, then fewest consistent
  placements), trying FILLED first.
- Deterministic: the search is bounded by a node budget per puzzle, never
  by the wall clock, so two runs on the same set write identical bytes.
- Every instance is always answered in format (unknown cells written as
  `.`) even if the search budget runs out.

## Run

```sh
node main.ts
```

It reads `/input/<id>/puzzle.txt` for every instance and writes
`/output/<id>/solution.txt` (one `#`/`.` line per row). For local testing:

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Test

```sh
node cli/makefun.mjs grade-local --kit <kit> --bot <repo> --driver docker
```

Practice set (10 instances): see the grade-local output for the score.
