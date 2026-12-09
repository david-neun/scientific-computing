# Direct checks against Nocedal (1980)

Published source: [Nocedal (1980), Table I and Sections 3–5](https://courses.grainger.illinois.edu/ece544na/fa2014/nocedal80.pdf).

## Wood function: function-evaluation counts

| Method | Published | Measured | Difference | Verified minimum |
|---|---:|---:|---:|---|
| BFGS | 45 | 65 | 20 | true |
| LBFGS_current m=3 | 74 | 88 | 14 | true |
| LBFGS_current m=4 | 67 | 59 | -8 | true |
| LBFGS_current m=8 | 56 | 50 | -6 | true |
| SQN_once m=3 | 74 | 2363 | 2289 | true |
| SQN_once m=4 | 67 | 612 | 545 | true |
| SQN_once m=8 | 56 | 109 | 53 | true |

The published decrease 74 → 67 → 56 as m increases is a qualitative target. Exact historical counts are not reproduced. Both scaling variants and every measured count are reported; the one-time-scaling variant is a sensitivity check, not the original historical program.

The current method changes base scaling each iteration. The one-time variant follows the paper's stated initial scaling, but both use our bisection search and may accept the first trial. The paper used cubic interpolation and required two trials for SQN. Its original code and hardware were not recreated. Differences cannot be attributed to one cause from this experiment.

## Quadratic termination: equation (17), p. 778

| n | m | Updates (prediction: ≤n) | Relative gradient | Max relative CG iterate difference | Passed |
|---:|---:|---:|---:|---:|---|
| 4 | 1 | 4 | 4.563e-17 | 2.246e-16 | true |
| 4 | 3 | 4 | 2.303e-17 | 1.761e-16 | true |
| 4 | 5 | 4 | 2.303e-17 | 1.761e-16 | true |
| 8 | 1 | 8 | 1.276e-17 | 4.315e-16 | true |
| 8 | 3 | 8 | 4.405e-17 | 4.588e-16 | true |
| 8 | 5 | 8 | 4.300e-18 | 4.515e-16 | true |
| 12 | 1 | 12 | 1.769e-17 | 8.810e-16 | true |
| 12 | 3 | 12 | 8.272e-17 | 9.566e-16 | true |
| 12 | 5 | 12 | 3.479e-17 | 8.933e-16 | true |

This is numerical evidence for a published mathematical result under its stated assumptions, not a proof or a claim of finite termination with the inexact Wolfe search. See the CSV for conjugacy and retained secant residuals.
