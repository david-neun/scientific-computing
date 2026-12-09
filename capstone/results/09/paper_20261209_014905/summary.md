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
| 4 | 1 | 4 | 3.125e-17 | 1.702e-16 | true |
| 4 | 3 | 4 | 6.852e-18 | 1.728e-16 | true |
| 4 | 5 | 4 | 6.852e-18 | 1.728e-16 | true |
| 8 | 1 | 8 | 3.818e-17 | 7.528e-16 | true |
| 8 | 3 | 8 | 5.394e-17 | 7.840e-16 | true |
| 8 | 5 | 8 | 1.014e-17 | 7.475e-16 | true |
| 12 | 1 | 12 | 1.690e-17 | 6.903e-16 | true |
| 12 | 3 | 12 | 4.338e-17 | 7.084e-16 | true |
| 12 | 5 | 12 | 1.370e-17 | 6.932e-16 | true |

This is numerical evidence for a published mathematical result under its stated assumptions, not a proof or a claim of finite termination with the inexact Wolfe search. See the CSV for conjugacy and retained secant residuals.
