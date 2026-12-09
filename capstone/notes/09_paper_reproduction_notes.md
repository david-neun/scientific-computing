# Direct reproduction checks for Nocedal (1980)

This addition connects the implementation to two identifiable results in Jorge Nocedal, “Updating Quasi-Newton Matrices with Limited Storage,” *Mathematics of Computation* 35(151), 773–782 (1980), [original paper](https://courses.grainger.illinois.edu/ece544na/fa2014/nocedal80.pdf), [DOI](https://doi.org/10.1090/S0025-5718-1980-0572855-7).

1. **Numerical comparison:** the Wood row of Table I, printed page 780, and the discussion on page 781. The target is the decrease in function evaluations as SQN's retained history grows from 3 to 4 to 8.
2. **Mathematical result checked numerically:** Section 3, equation (17), page 778. On strictly convex quadratics, a fixed positive-definite base matrix and exact line searches make SQN follow fixed-preconditioner conjugate gradient and terminate within the dimension in exact arithmetic.

These checks do not reconstruct the historical program or reproduce its exact evaluation counts. A numerical check of the theorem is evidence on the selected cases, not a new proof. Both successful matches and differences are retained below.

## Run it

From the repository root:

```bash
julia capstone/09_paper_reproduction_tests.jl
julia capstone/09_paper_reproduction.jl
```

The runner creates a fresh `capstone/results/09/paper_<UTC timestamp>/` directory. It refuses to overwrite an existing directory. `--output NEW_DIRECTORY` can select a different fresh destination. No packages need installation; all dependencies are Julia standard libraries. Keep `04_wolfe_line_search.jl`, `05_bfgs.jl`, and `06_lbfgs.jl` alongside the new files.

The recorded run is [paper_20261209_014905](../results/09/paper_20261209_014905/summary.md). It used Julia 1.12.7, Float64, Linux x86-64, and one Julia/BLAS thread. These are additional runs; they are not measurements from the original 105-case Apple M3 experiment. No cross-machine runtime comparison is made.

## Wood: definition, measurements, and limitations

We implement the standard objective directly:

\[
f(x)=100(x_2-x_1^2)^2+(1-x_1)^2+90(x_4-x_3^2)^2+(1-x_3)^2
     +10(x_2+x_4-2)^2+\tfrac{1}{10}(x_2-x_4)^2.
\]

It has its unique zero at `(1,1,1,1)`. The starting point is `(-3,-1,-3,-1)`. The six residuals and this start are documented in the [official Ceres Solver implementation of the Moré–Garbow–Hillstrom problems, TestProblem14](https://ceres-solver.googlesource.com/ceres-solver/+/refs/tags/2.1.0/examples/more_garbow_hillstrom.cc). We implement the objective and its analytic gradient ourselves; no Ceres code or optimizer is called. Nocedal refers to Davidon and Nazareth (1977) for starting points rather than printing them. The original 1977 problem listing was not recovered, so agreement of that historical starting point is an assumption, not a verified fact.

| Method | Nocedal Table I: f calls | Current code: f calls | One-time base: f calls |
|---|---:|---:|---:|
| BFGS | 45 | 65 | — |
| L-BFGS / SQN, m=3 | 74 | 88 | 2363 |
| L-BFGS / SQN, m=4 | 67 | 59 | 612 |
| L-BFGS / SQN, m=8 | 56 | 50 | 109 |

The published Wood BFGS entry is **45**, verified visually in the scan. All seven new runs reached the known minimum with Euclidean gradient norm at most `1e-8`. Every accepted step was independently checked against both strong Wolfe conditions. Function and gradient counters were checked against separately counted callbacks. All counts include the initialization call; independent post-run verification is excluded.

The current L-BFGS reproduces the downward evaluation-count trend for this specific problem and these memory sizes. It does not reproduce the exact numbers or a universal improvement with memory. Our BFGS/current-L-BFGS ranking also differs from the paper: current `m=4,8` use fewer objective calls than our BFGS baseline, whereas Table I's BFGS uses fewer than all three SQN cases. This disagreement remains visible.

The one-time-base column is a sensitivity check. It reuses the existing two-loop recursion and search while retaining `gamma=(s0'y0)/(y0'y0)` after the first accepted curvature pair, reflecting the initial scaling described on page 781. The current solver recomputes gamma from its newest pair. Neither column is presented as the original 1980 program.

| Setting | Paper | This comparison |
|---|---|---|
| Function and dimension | Wood, n=4 | Standard Wood, n=4 |
| History sizes | 3, 4, 8 | 3, 4, 8 |
| Gradient threshold | 1e-8 | Euclidean norm ≤1e-8 |
| Wolfe constants | 0.0001, 0.9 | 0.0001, 0.9 |
| Trial generation | Safeguarded cubic interpolation | Existing bracketing and bisection |
| SQN acceptance | At least two trial step lengths | First trial may be accepted |
| Base scaling | Scaled after first iteration | Both newest-pair and one-time variants reported |
| Arithmetic/environment | Burroughs B6700, double-length arithmetic | Julia Float64 on Linux |

The shared current search uses initial step 1, maximum 1024, growth factor 2, and caps of 20 bracketing and 50 zoom iterations. No parameter is selected using the historical counts. The experiment does not isolate which historical difference explains the discrepancy. It is a **partial numerical replication of the published trend**, with an explicit comparison of the unmatched counts.

## Quadratic termination and CG equivalence

The test constructs `A=Q*diag(1:n)*Q'` with a deterministic orthogonal Householder reflection Q, stores A symmetrically, and starts at `Q*ones(n)` so every eigenmode is excited. The objective is `x'Ax/2`. For dimensions `4,8,12` and history sizes `1,3,5`, it uses the existing two-loop implementation with **fixed H0=I** and the analytic line minimizer

\[
\alpha_k=-\frac{g_k^T p_k}{p_k^T A p_k}.
\]

An independent conjugate-gradient implementation supplies the comparison iterates. All nine cases finished in exactly n updates. Across them:

| Check | Largest measured residual |
|---|---:|
| Final gradient norm / initial gradient norm | 5.394e-17 |
| Relative discrepancy between corresponding SQN and CG iterates | 7.841e-16 |
| Normalized A-conjugacy residual | 2.473e-13 |
| Retained secant-equation residual | 1.064e-15 |

The CSV defines and records these metrics. The secant check uses the retained conjugate directions, as required by equation (6); it does not assert simultaneous old secant equations for arbitrary nonlinear steps. The exact-step driver is a dedicated theorem experiment. The main solvers still use strong Wolfe search, for which termination within n iterations is not promised.

## Validation and provenance

The new test suites passed **169 checks**: 9 for the Wood definition/gradient, 63 for measured solves and safeguards, 91 for quadratic/CG equivalence, and 6 for output and overwrite protection. Tests do not force measured counts to equal the paper or require a preferred memory ranking.

`wood_comparison.csv` includes all seven runs, status, objective/gradient checks, evaluation counts, and differences from the paper. `quadratic_termination.csv` includes all nine theorem cases. `metadata.txt` records settings, machine information, source links, and SHA-256 hashes. The existing 04–07 algorithms and benchmark results are unchanged.

The report can claim a direct comparison with Table I, replication of its Wood memory trend under the disclosed protocol, and numerical confirmation of the Section 3 result on nine cases. It should not claim exact reproduction of Table I or guarantee that every larger history performs better.
