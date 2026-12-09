# 08 — Results and discussion

Draft results section for the Scientific Computing capstone. All measurements below come from David's uploaded **full run on the Apple M3**, not from the earlier Linux validation run.

## Main finding

On the tested problems, L-BFGS retained much less curvature data than full BFGS while reaching the prescribed target in every case. Increasing the history limit often reduced the number of updates on the ill-conditioned quadratics, but the additional work per update could increase elapsed time. The largest tested history was therefore not consistently the fastest choice.

The study contains 105 problem/method cases. Full BFGS reached the verified target in 15 of 15 cases, L-BFGS in 75 of 75 configurations, and GD with strong Wolfe in 11 of 15 cases. The remaining four GD runs exhausted the 20,000-update budget. No case was recorded as a code exception.

## Experimental setup

| Item | Setting |
| --- | --- |
| Run | `full_20261207_161320`; metadata start 2026-12-07 16:13:21 UTC |
| Computer and software | Apple M3; Julia 1.12.7; `arm64-apple-darwin25.5.0`; OpenBLAS ILP64 |
| Threads | One Julia thread and one BLAS thread |
| Controlled quadratics | n = 50, 200; κ = 1, 10, 100, 1,000, 10,000 |
| Additional quadratic dimensions | n = 500, 1,000 at κ = 100 |
| Nonlinear family | Chained extended Rosenbrock, n = 2, 10, 50 |
| Methods | GD + strong Wolfe; full BFGS; L-BFGS with m = 1, 3, 5, 10, 20 |
| Stopping rule | Euclidean gradient norm at most 10⁻⁶; at most 20,000 completed updates |
| Shared line search | Strong Wolfe; c₁ = 10⁻⁴, c₂ = 0.9, initial α = 1, maximum α = 1,024 |
| Initial inverse approximation | Full BFGS starts at I; L-BFGS uses curvature scaling after the first retained pair |
| Timing | One complete unmeasured warm-up, followed by three measured solves; reported statistic is the median |
| History and garbage collection | Teaching trajectories disabled; garbage collection before each measured solve |

The quadratic family is

\[
f(x)=\tfrac12 x^TAx,\qquad
A=Q\operatorname{diag}(\lambda_1,\ldots,\lambda_n)Q^T,
\qquad \lambda_i=\kappa^{(i-1)/(n-1)}.
\]

Here Q is a reproducible orthogonal Householder reflection. The minimum eigenvalue remains one, the maximum is κ, and the known minimizer is zero. Applying the matrix through its factors requires no dense problem matrix. For fixed dimension, all methods and condition numbers use the same start, with equal nonzero coordinates in the eigenvector basis.

The nonlinear family is explicitly the chained form

\[
f(x)=\sum_{i=1}^{n-1}\left[(1-x_i)^2+100(x_{i+1}-x_i^2)^2\right],
\]

with alternating initial coordinates −1.2 and 1. Its known global minimizer is the vector of ones. A single prescribed condition number is not assigned to this nonlinear family.

The experiment runner verifies each reported convergence using the gradient norm, an objective gap at most 10⁻⁸, and infinity-norm error from the known solution at most 10⁻⁴. These extra checks distinguish a small gradient from reaching the known minimum.

## Conditioning and history size

The following table fixes the dimension at n = 200. Entries are completed updates. A dagger marks a run that reached the budget without meeting the target.

| κ | GD + Wolfe | BFGS | L-BFGS m=1 | L-BFGS m=3 | L-BFGS m=5 | L-BFGS m=10 | L-BFGS m=20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 10 | 46 | 60 | 27 | 25 | 25 | 24 | 26 |
| 100 | 532 | 101 | 93 | 91 | 90 | 84 | 85 |
| 1,000 | 5,818 | 153 | 320 | 305 | 283 | 273 | 264 |
| 10,000 | 20,000† | 179 | 1,114 | 956 | 897 | 874 | 839 |

For GD, the number of updates rose from 532 at κ = 100 to 5,818 at κ = 1,000, and the target was still unmet after 20,000 updates at κ = 10,000. Full BFGS took 101, 153, and 179 updates on those same three problems. L-BFGS with m = 5 took 90, 283, and 897 updates.

![Updates versus condition number at n=200](../results/08/figures/08_conditioning_n200.png)

Figure 1. Both axes use logarithmic scales. The cross at κ = 10,000 marks GD's budget exhaustion, not convergence in 20,000 updates. All other displayed points reached the verified target.

For the hardest quadratic at n = 200, increasing m from 1 to 20 reduced L-BFGS updates from 1,114 to 839, a reduction of approximately 24.7%. More curvature pairs helped on this case. The benefit was not universal: at κ = 100, m = 10 took 84 updates while m = 20 took 85. A conclusion that increasing m always decreases the iteration count would contradict these measurements.

## Fewer updates did not always mean a faster solve

For n = 200 and κ = 10,000, every method in this table reached the verified target. Timings are milliseconds, with the observed minimum and maximum across three measured solves.

| Method | Updates | f calls | g calls | Median ms | Observed range ms |
| --- | --- | --- | --- | --- | --- |
| BFGS | 179 | 1,395 | 197 | 12.917 | 12.882–13.460 |
| L-BFGS m=1 | 1,114 | 1,232 | 1,127 | 4.428 | 4.404–4.434 |
| L-BFGS m=3 | 956 | 1,015 | 968 | 4.272 | 4.069–4.503 |
| L-BFGS m=5 | 897 | 943 | 908 | 4.293 | 4.101–4.311 |
| L-BFGS m=10 | 874 | 924 | 881 | 4.423 | 4.420–4.525 |
| L-BFGS m=20 | 839 | 876 | 847 | 5.524 | 5.520–5.681 |

![Effect of history size on updates and elapsed time](../results/08/figures/08_history_tradeoff.png)

Figure 2. Increasing m reduced updates on this problem, but elapsed time was lowest in the middle of the tested range. Time markers are medians; whiskers show the observed minimum–maximum, not confidence intervals.

L-BFGS with m = 20 used fewer updates than m = 5, but its median time was about 28.7% greater: 5.524 ms compared with 4.293 ms. A plausible algorithmic explanation is the additional work in the two-loop recursion: keeping more pairs increases the work per direction, which can outweigh the saved updates. The experiment measures total solve time and does not separately profile that recursion, so this explanation should not be presented as a measured cost breakdown.

The medians for m = 3 and m = 5 were close, and their observed ranges overlapped. Three repetitions do not establish a reliable winner between those choices. The evidence supports a tradeoff and a useful middle range on this problem, not a universal optimal m.

Evaluation counts also matter. BFGS used 179 updates and 1,395 objective evaluations; L-BFGS with m = 5 used 897 updates but only 943 objective evaluations. Their gradient counts went in the opposite direction: 197 for BFGS and 908 for L-BFGS. The number of updates alone therefore does not describe the computational work, especially for other applications where objective and gradient costs differ.

## Curvature storage as dimension increases

At fixed κ = 100, the recorded final curvature-state sizes were:

| Dimension n | BFGS curvature bytes | L-BFGS m=5 curvature bytes |
| --- | --- | --- |
| 50 | 20,048 | 8,904 |
| 200 | 320,048 | 30,504 |
| 500 | 2,000,048 | 73,704 |
| 1000 | 8,000,048 | 145,704 |

![Stored curvature size versus dimension](../results/08/figures/08_curvature_storage.png)

Figure 3. Both axes use logarithmic scales. Sizes include the measured matrix or history object and its containers. They exclude other solver workspace and problem data. The plotted L-BFGS histories retain their configured number of pairs on these cases.

The leading Float64 payload of a dense n by n matrix is

\[
8n^2\text{ bytes}.
\]

For ℓ retained L-BFGS pairs, the s and y vectors have leading payload

\[
2\ell n\times8=16\ell n\text{ bytes},\qquad \ell\le m.
\]

Thus the dense matrix grows quadratically with dimension, while the pair data grow linearly when m is fixed. The recorded sizes follow these different growth patterns; they also include implementation-dependent object and container storage.

At n = 1,000, BFGS stored approximately 8.000 MB of curvature data, compared with 0.146 MB for L-BFGS with m = 5. These are decimal units: 1 MB = 1,000,000 bytes. On this same case, their median solve times were 442.422 ms and 1.454 ms respectively. This is a comparison of the implemented solvers on this benchmark and machine; it is not a general speed ratio between optimized BFGS and L-BFGS libraries.

**Do not call these sizes peak memory.** `curvature_state_bytes` measures the returned curvature object. `median_allocated_bytes` counts cumulative allocations during the whole solve. For example, the n = 1,000 BFGS solve accumulated approximately 1.571 GB of allocations despite its final curvature matrix occupying about 8 MB. Allocated storage can be reclaimed and reused during a solve. Peak process memory was not measured. GD's zero curvature-state entry means it stores no curvature matrix or pairs; it still uses memory.

## Chained Rosenbrock

The nonlinear results, in completed updates, were:

| Method | n=2 updates | n=10 updates | n=50 updates |
| --- | --- | --- | --- |
| GD + Wolfe | 10,950 | 20,000† | 20,000† |
| BFGS | 34 | 81 | 267 |
| L-BFGS m=1 | 48 | 165 | 507 |
| L-BFGS m=3 | 37 | 91 | 316 |
| L-BFGS m=5 | 35 | 79 | 291 |
| L-BFGS m=10 | 34 | 71 | 270 |
| L-BFGS m=20 | 34 | 65 | 268 |

![Chained Rosenbrock update counts](../results/08/figures/08_rosenbrock_updates.png)

Figure 4. Crosses and daggers indicate runs that exhausted the budget. The starting-point rule and stopping tolerance are unchanged across methods.

Full BFGS and every tested L-BFGS history size reached the known minimum for all three dimensions. At n = 50, BFGS took 267 updates and L-BFGS with m = 20 took 268. L-BFGS with m = 1 took 507. Keeping more history substantially reduced updates on this nonlinear example.

The time tradeoff remained: at n = 50, L-BFGS with m = 5 had a median of 0.661 ms, while m = 20 had a median of 0.849 ms. The nearly identical medians for m = 3 and m = 5 should not be overinterpreted. These examples do not establish that one method or one history size is best for every nonlinear problem.

## Runs that reached the update limit

All four unsuccessful full-profile cases used GD with strong Wolfe:

| Problem | n | κ | Final gradient norm | Update limit |
| --- | --- | --- | --- | --- |
| Quadratic | 50 | 10,000 | 5.695059e-04 | 20000 |
| Quadratic | 200 | 10,000 | 3.343440e-04 | 20000 |
| Chained Rosenbrock | 10 | unspecified | 4.437317e-06 | 20000 |
| Chained Rosenbrock | 50 | unspecified | 1.258929e-04 | 20000 |

Every listed gradient norm remains above 10⁻⁶. In particular, the n = 10 Rosenbrock run had a very small objective, approximately 3.69 × 10⁻¹², but its gradient norm was about 4.44 × 10⁻⁶. It correctly remained classified as not converged under the chosen rule.

Keep these outcomes in the report. They show the performance achieved under a common budget. They do not show that GD can never converge on those problems, nor should their elapsed times be ranked as times to successful convergence.

## Verification of the supplied results

- The terminal transcript reports 63 passing tests: 15 quadratic checks, 7 Rosenbrock checks, 34 experiment checks, and 7 CSV/plot checks.
- The summary contains exactly the 105 expected problem/method combinations, with no duplicates or missing cases.
- All 105 console rows agree with the CSV on problem, dimension, method, history limit, updates, status, and target verification.
- All recorded success flags agree with the stated scalar thresholds. Each failed case is at the configured update limit.
- Every row reports three repetitions and consistent numerical outcomes across repetitions. Recorded compilation time inside measured solves is zero.
- No skips or resets were recorded in these cases. The safeguards remain part of the implementation even though this experiment did not trigger them.
- All ten source hashes in the metadata match the delivered source files available for this review.

This is a consistency review of the supplied experiment records. The experiment runner performed the point and gradient checks on the Mac; this review did not independently recompute the final vectors from those solves.

## Limits of the conclusions

The study uses one prescribed eigenvalue family and one starting-point rule, plus three chained Rosenbrock dimensions. It does not sample a broad distribution of optimization problems. Repeating the same solve measures timing variability rather than variation across different problem instances. A different orthogonal rotation alone would not broaden this exact-arithmetic experiment substantially because the methods with scalar initialization are orthogonally invariant.

The timing comparison applies to these implementations and settings: one thread, allocating callbacks, a common line search, and the chosen inverse-approximation scaling. Full BFGS and L-BFGS do not use identical scaling strategies. Very small time differences, particularly for one-update problems, should not support strong ranking claims. The absolute gradient criterion is fixed; initial gradient norms and relative solution difficulty can vary across cases.

## Conclusion suitable for the report

On the tested quadratic and chained Rosenbrock problems, L-BFGS reached the verified targets while using substantially less stored curvature data than full BFGS at larger dimensions. Increasing history size generally reduced updates on the more ill-conditioned quadratics, but the larger history also increased the work needed to compute a direction. As a result, the largest tested history did not consistently give the shortest runtime. The measurements support selecting history size as a tradeoff among convergence, evaluations, elapsed time, and storage rather than optimizing iteration count alone.

## What to complete next

The implementation and planned experiment run are complete. This document supplies the results and discussion section. The remaining capstone work is to assemble the complete report and prepare to explain it:

1. Introduce the optimization problem and the research question about history size and conditioning.
2. Explain gradient descent, the strong Wolfe conditions, the BFGS secant update, and the L-BFGS two-loop recursion using the earlier mathematical notes.
3. Incorporate the setup, selected tables, figures, and limitations from this document.
4. Add the appropriate algorithm references, run instructions, and any formatting required by the course.
5. Practice explaining why positive curvature matters, why L-BFGS stores pairs instead of a matrix, and why fewer updates can still take longer.

Preserve the original `raw_runs.csv`, plots, and metadata from the Mac alongside the code. The review package includes copies of the uploaded summary and metadata so the tables and figures remain tied to their source data. It does not replace the full experiment output directory.

## Source data

- [Uploaded full-run summary](../results/08/data/summary.csv)
- [Uploaded full-run metadata](../results/08/data/metadata.txt)
- [Review validation and source checksums](../results/08/data/validation.txt)

Figure data come directly from those summary rows. Figure 1 selects quadratic rows with n = 200; Figure 2 additionally selects κ = 10,000 and L-BFGS; Figure 3 selects quadratic rows at κ = 100; Figure 4 selects the chained Rosenbrock rows. PNG files are for convenient preview; corresponding SVG files provide scalable versions for the report.
