# 07 — Experiments: conditioning, history size, and cost

The solvers through milestone 06 are implemented and tested. Now the capstone moves from demonstrations to evidence: how does L-BFGS history size affect convergence as the problem becomes more ill-conditioned, and what does that choice cost in time and storage?

## Start here

Extract the files from `capstone_experiments.zip` directly into the existing `capstone/` directory. Keep the existing files from milestones 02–06 there. Do not put these new scripts in `visualizations/` or in an extra nested `capstone/` directory.

| New file | Purpose |
| --- | --- |
| `07_benchmark_problems.jl` | Quadratics with a prescribed condition number and chained Rosenbrock problems |
| `07_run_experiments.jl` | Runs the comparisons and saves measurements and settings |
| `07_plot_results.jl` | Draws SVG charts from the saved CSV data |
| `07_experiment_tests.jl` | Checks the problem definitions and experiment machinery |
| `07_experiment_notes.md` | This guide |
| `07_experiment_preview.png` | Example iteration chart from a validation run |

These scripts use Julia standard libraries. No package installation or `--project` option is needed. They find their dependencies using `@__DIR__`, so the following commands work from any terminal directory on your Mac.

First run the tests:

```bash
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/07_experiment_tests.jl"
```

Expect 63 passing tests across four test sets. Then run the quick study:

```bash
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/07_run_experiments.jl" --quick
```

After checking its output, run the full study for the report:

```bash
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/07_run_experiments.jl" --full
```

Each run creates its own timestamped folder inside `capstone/results/07/` and prints the full location. A nonempty output folder is never overwritten. Close other heavy applications while measuring runtime. Wall-clock times depend on your computer and its current workload.

## Understand the two experimental controls

The condition number measures the contrast between the largest and smallest curvature of our positive definite quadratic:

\[
\kappa(A)=\frac{\lambda_{\max}(A)}{\lambda_{\min}(A)}.
\]

Imagine walking down a bowl. When its curvature is the same in every direction, the contour lines are circles. When one direction is much steeper, the contours stretch into ellipses. Gradient descent can spend many steps crossing the narrow direction while making slow progress along the shallow direction.

The history limit \(m\) tells L-BFGS how many recent curvature pairs it may retain. Each pair is

\[
s_k=x_{k+1}-x_k,\qquad
y_k=\nabla f(x_{k+1})-\nabla f(x_k).
\]

Here \(s_k\) says where we moved, and \(y_k\) says how the gradient changed. Increasing \(m\) preserves more information about these changes. It also increases storage and the work in each two-loop recursion. It does not guarantee fewer iterations or a shorter runtime.

Our main question is: **as \(\kappa\) increases, how does changing \(m\) affect the work required to reach the same stopping tolerance?**

## The controlled quadratic, from mathematics to code

For dimension \(n\), choose geometrically spaced eigenvalues:

\[
\lambda_i=\kappa^{(i-1)/(n-1)},\qquad i=1,\ldots,n.
\]

Therefore \(\lambda_1=1\), \(\lambda_n=\kappa\), and every eigenvalue is positive. When \(\kappa=1\), all the eigenvalues equal one.

Generate a reproducible unit vector \(v\), and define

\[
Q=I-2vv^T.
\]

Since \(v^Tv=1\), this symmetric matrix is orthogonal:

\[
Q^TQ=(I-2vv^T)^2
=I-4vv^T+4v(v^Tv)v^T
=I.
\]

Now define

\[
A=Q\operatorname{diag}(\lambda_1,\ldots,\lambda_n)Q^T,
\qquad f(x)=\tfrac12x^TAx.
\]

The columns of \(Q\) are eigenvectors of \(A\), with the prescribed eigenvalues. Thus \(A\) is symmetric positive definite, its condition number is exactly \(\kappa\) in exact arithmetic, and

\[
\nabla f(x)=Ax,\qquad \nabla^2f(x)=A,\qquad x_*=0,\qquad f_*=0.
\]

For completeness, differentiating the quadratic component by component gives

\[
\frac{\partial f}{\partial x_k}
=\frac12\sum_j A_{kj}x_j+\frac12\sum_i A_{ik}x_i
=\sum_j A_{kj}x_j,
\]

where the last equality uses symmetry. Differentiating this expression with respect to \(x_\ell\) gives \(A_{k\ell}\).

The code applies \(Q\) as `x - 2*dot(v,x)*v`. It never constructs a dense \(A\). Objective and gradient evaluation require work and storage proportional to \(n\); a dense problem matrix therefore does not obscure the solvers' different storage requirements. A small dense matrix is constructed only in the tests to check the spectrum independently.

Every method starts at

\[
x_0=Q\frac{\boldsymbol{1}}{\sqrt n}.
\]

This point has Euclidean norm one and a nonzero component in every eigendirection. For a fixed dimension and seed, the rotation and starting point stay the same as \(\kappa\) varies. We hold \(\lambda_{\min}=1\) fixed and increase \(\lambda_{\max}\).

## The nonlinear problem

We explicitly choose the **chained** extended Rosenbrock function:

\[
f(x)=\sum_{i=1}^{n-1}\left[(1-x_i)^2+100(x_{i+1}-x_i^2)^2\right].
\]

Neighboring terms share variables. This differs from a sum of independent two-variable Rosenbrock blocks. At \(n=2\), it is the same Rosenbrock function used in the earlier demos.

For one term, set \(t_i=x_{i+1}-x_i^2\). The chain rule gives its two contributions:

\[
\frac{\partial}{\partial x_i}\left[(1-x_i)^2+100t_i^2\right]
=-2(1-x_i)+200t_i(-2x_i)
=2(x_i-1)-400x_it_i,
\]

\[
\frac{\partial}{\partial x_{i+1}}\left[(1-x_i)^2+100t_i^2\right]
=200t_i.
\]

The gradient loop adds both contributions for every term, so an interior coordinate receives contributions from two neighboring terms. In component form,

\[
g_1=2(x_1-1)-400x_1(x_2-x_1^2),
\]

\[
g_i=200(x_i-x_{i-1}^2)+2(x_i-1)-400x_i(x_{i+1}-x_i^2),
\quad 2\le i\le n-1,
\]

\[
g_n=200(x_n-x_{n-1}^2).
\]

All terms in the objective are nonnegative; setting every coordinate to one makes every term zero. Thus the known global minimizer is \(x_*=\boldsymbol{1}\), with \(f_*=0\). The initial coordinates alternate between \(-1.2\) and \(1\).

This nonlinear problem does not have a single prescribed condition number. Its CSV `kappa` entry is `NaN`, meaning unspecified. A small gradient alone need not identify the global minimum of a nonconvex problem, which is why the experiment also checks the known solution.

## Experimental design

| Setting | Quick profile | Full profile |
| --- | --- | --- |
| Main quadratic dimensions | 20 | 50, 200 |
| Condition numbers at each main dimension | 1, 10, 100, 1,000 | 1, 10, 100, 1,000, 10,000 |
| Additional dimensions, only at \(\kappa=100\) | 50, 200 | 500, 1,000 |
| Rosenbrock dimensions | 2, 10 | 2, 10, 50 |
| L-BFGS history limits \(m\) | 1, 5, 10 | 1, 3, 5, 10, 20 |
| Methods per problem | GD + Wolfe, BFGS, three L-BFGS configurations | GD + Wolfe, BFGS, five L-BFGS configurations |
| Problem/method cases | 40 | 105 |
| Measured repetitions per case | 2 | 3 |
| Maximum completed updates per solve | 3,000 | 20,000 |

All methods use the same starting point for each problem, Euclidean gradient stopping tolerance \(10^{-6}\), and strong Wolfe search settings:

\[
c_1=10^{-4},\quad c_2=0.9,\quad \alpha_0=1,\quad \alpha_{\max}=1024.
\]

The growth factor is two; the bracketing and zoom limits are 20 and 50. Using the same line search helps compare the direction choices. We retain the earlier implementations' initialization: full BFGS starts from \(I\), while L-BFGS uses curvature scaling after storing its first pair.

The absolute gradient criterion is fixed across cases. Initial gradient norms can change with dimension and condition number; they are recorded in the CSV. The experiment does not claim identical relative error at termination for every problem.

## What the measurements mean

Before measuring a case, the runner performs one complete unmeasured solve with the same problem and settings. This warms up the relevant code. It then runs garbage collection before each measured repetition, uses one BLAS thread, and saves each repetition separately. Julia thread count and environment details are recorded.

Every solver uses `store_history=false`. Teaching trajectories would otherwise add storage proportional to the number of updates times the dimension.

| Field | Meaning |
| --- | --- |
| `iterations` | Number of completed point updates |
| `f_calls`, `g_calls` | Solver objective and gradient evaluations, including initialization and line searches |
| `median_seconds` | Median elapsed solve time after warm-up |
| `min_seconds`, `max_seconds` | Range of the measured solve times |
| `median_allocated_bytes` | Median cumulative bytes allocated during a solve; includes temporary arrays and callback allocations |
| `curvature_state_bytes` | `Base.summarysize` of the final BFGS matrix or L-BFGS history object |
| `retained_pairs` | Actual number of pairs left in L-BFGS at the end, at most \(m\) |
| `skipped`, `resets` | Curvature updates skipped and safeguard resets |
| `repeat_consistent` | Whether repeated runs agree on status, iterations, evaluation counts, and gradient norm |
| `max_compile_seconds` | Largest recorded compilation time inside a measured repetition |

Timing includes allocation and any garbage collection during the solve. It excludes problem construction, warm-up, verification of the answer, file output, and plotting. The independent verification calls are also excluded from the solver's reported evaluation counts.

**Stored curvature size, cumulative allocations, and peak memory are different quantities.**

- Stored curvature size describes the returned matrix or history object, including containers and their storage. It excludes other solver workspace and problem data. GD has zero curvature-state bytes because it keeps no such matrix or history, not because the algorithm needs zero memory.
- Cumulative allocated bytes count allocations over the whole solve. Memory allocated, freed, and allocated again contributes repeatedly. This number can be much larger than the memory needed at one instant.
- This suite does **not** measure peak process memory. Do not label either of the preceding quantities as peak RAM.

The leading numerical payload is \(8n^2\) bytes for one dense Float64 matrix, compared with \(16n\ell\) bytes for the \(s/y\) vectors in \(\ell\le m\) retained pairs. Measured object sizes also include scalars, vector headers, and container storage, so they need not equal these payload formulas. At very small dimensions, container overhead matters.

## Reading status and success

`status=converged` means the solver reached its gradient tolerance. The experiment independently checks that result. It sets `known_minimum_reached=true` only if all of the following hold:

\[
\text{status is converged},\qquad
\|\nabla f(x)\|_2\le10^{-6},\qquad
|f(x)-f_*|\le10^{-8},\qquad
\|x-x_*\|_\infty\le10^{-4}.
\]

The configurable tolerance is used if calling the runner programmatically with a different setting.

`maxiter` means the update budget was exhausted. It is a recorded numerical outcome, not automatically a programming error. Keep such results in the report and state the budget. A line-search failure is likewise recorded under its actual status. Exceptions produce `status=error` and a diagnostic in `errors.txt`; do not count those rows as successful comparisons.

The iteration and evaluation plots show successful targets as circles and missed targets as crosses. A cross at 20,000 updates does not mean the solver converged in 20,000 updates. Runtime and curvature-storage plots include only runs that passed the known-minimum checks. Always read the CSV statuses alongside the charts.

## Files produced by a run

| Output | Use |
| --- | --- |
| `summary.csv` | One row per problem/method case; primary table for analysis |
| `raw_runs.csv` | Individual repetitions, including elapsed time, allocations, GC time, and compilation time |
| `metadata.txt` | Environment, parameters, conventions, and SHA-256 hashes of the relevant source files |
| `errors.txt` | Exception diagnostics; empty if no cases raised exceptions |
| `plots/` | Six SVG charts for quick; nine for full |

Rows are flushed as cases complete. If interrupted, previously written results remain available. An incomplete run should be identified as incomplete; a later invocation starts a new folder rather than silently mixing runs.

The SVGs open in a web browser and scale without becoming blurry. The plotting script can regenerate charts from an existing `summary.csv`:

```bash
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/07_plot_results.jl" "/absolute/path/to/the/run/summary.csv"
```

The runner also accepts `--repeats=N`, `--maxiter=N`, `--seed=N`, and `--output=PATH`. Use a new output folder. Changes to these options are recorded in the metadata. Use at least three measured repetitions for the full report; increasing repetitions can help assess noisy timing results.

## What the validation runs showed

The new machinery passed 63 tests using Julia 1.12.7 on a separate Linux validation machine. The tests check the quadratic spectrum, an independent finite-difference Rosenbrock gradient, measurement records, failure handling, CSV output, and SVG generation.

| Validation run | Cases | Measured solves | Known minima verified | Update-budget limits | Code exceptions |
| --- | --- | --- | --- | --- | --- |
| Quick | 40 | 80 | 37 | 3 | 0 |
| Full | 105 | 315 | 101 | 4 | 0 |

The full run's four budget limits were all GD: quadratics with \(\kappa=10{,}000\) at dimensions 50 and 200, and chained Rosenbrock at dimensions 10 and 50. All repeated runs agreed on the checked numerical results, and recorded compilation time inside measured solves was zero. These observations validate the handoff; run the suite on your Mac for the measurements you report. Iteration counts can vary with floating-point and library differences.

The included preview uses the quick quadratic at \(n=20\):

| Condition number | GD + Wolfe | BFGS | L-BFGS m=1 | L-BFGS m=5 | L-BFGS m=10 |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 1 | 1 | 1 |
| 10 | 45 | 24 | 27 | 24 | 23 |
| 100 | 564 | 27 | 94 | 75 | 63 |
| 1,000 | 3,000; target not reached | 28 | 326 | 225 | 181 |

![Example convergence comparison from the validation machine](../results/figures/07_experiment_preview.png)

At dimension 200 and \(\kappa=100\), the full validation run took 84 updates for L-BFGS with \(m=10\), but 85 with \(m=20\). This is a concrete reminder to measure the effect of history size instead of assuming that more history always improves convergence.

## Turn the results into the capstone discussion

| Plot or data | Question to answer |
| --- | --- |
| Quadratic updates versus condition number, fixed \(n\) | Which methods become more sensitive as the curvature contrast grows? |
| L-BFGS curves for different \(m\) | Does more history help on this family, and where do improvements level off or reverse? |
| Objective calls and CSV gradient calls | How much line-search work accompanies the updates? |
| Median time versus condition number | Do fewer updates also mean a shorter measured solve? |
| Time versus dimension at \(\kappa=100\) | How does the cost change as the vectors get larger? |
| Stored curvature bytes versus dimension | How do the observed sizes compare with quadratic and linear growth in \(n\)? |
| Chained Rosenbrock results | Do the same conclusions hold for this nonlinear family? |

Keep claims limited to the tested settings. This design uses one prescribed spectrum family and one starting-point rule. Timing repetitions measure timing variability; they are not independent randomly sampled optimization problems. A different Householder seed changes orientation, but these methods are orthogonally invariant in exact arithmetic under the chosen scalar initialization, so that alone does not establish broad problem diversity.

A defensible conclusion compares success, updates, evaluations, elapsed time, and storage together. For example: “On the tested quadratics at fixed dimension, increasing history from 1 to 10 reduced L-BFGS updates as the condition number increased; the runtime benefit depended on the extra work per iteration.” Check your actual results before using that statement.

After running the full profile, share `summary.csv` and `metadata.txt`. Review `raw_runs.csv` if timing variability needs investigation. The next milestone is to select the report figures, explain the observed tradeoffs, and prepare the short mathematical explanation of the algorithms and their safeguards.
