# L-BFGS: a direction from a limited curvature history

Your milestone 05 results are verified: all 69 BFGS tests passed on your Mac,
the quadratic converged in four updates, and the nonlinear Rosenbrock check
converged in 34. The next solver uses the same curvature observations with
bounded storage.

## Read the BFGS result before changing algorithms

At the first accepted point x1 = (1.75,-0.125), the gradient is
g1 = (1.75,-1.125). Your first inverse-Hessian approximation is

$$H_1\approx\begin{bmatrix}
1.043418&-0.001072\\
-0.001072&0.111138
\end{bmatrix}.$$

The second coordinate has greater curvature: the true Hessian of our
quadratic is diag(1,9). The approximation has learned to scale motion in
that coordinate down toward the inverse curvature 1/9.

The printed secant residual,

$$\|H_1y_0-s_0\|_2=1.159\times10^{-15},$$

checks the newest observation, not equality with the entire true inverse
Hessian. BFGS has learned how its inverse approximation should act on y0.

The resulting next direction is approximately (-1.827188,0.126906), instead
of gradient descent's (-1.75,1.125). This explains the more direct path in
the previous plot. The 34-update Rosenbrock run is another correctness check;
it does not establish a universal iteration count for BFGS.

## What L-BFGS keeps

After an accepted step, the same vectors are available:

$$s_k=x_{k+1}-x_k,\qquad y_k=g_{k+1}-g_k,\qquad
\rho_k=\frac{1}{s_k^Ty_k}.$$

Full BFGS keeps an n by n matrix. L-BFGS keeps up to m recent accepted pairs
and their scalar rho values. With m=3, for example:

| Accepted pair | Stored pair indices, oldest to newest |
|---:|---|
| 0 | 0 |
| 1 | 0, 1 |
| 2 | 0, 1, 2 |
| 3 | 1, 2, 3 |
| 4 | 2, 3, 4 |

The oldest pair is discarded when a new safe pair arrives. An unsafe pair is
skipped without discarding usable history. The code owns copies of vectors,
so later changes to callback work buffers cannot overwrite stored data.

The solver still needs the product Hk*gk. It computes that product directly
using vector operations. It never constructs the full Hk.

## How the two-loop recursion works

The standard two-loop method applies the inverse-BFGS updates to a vector.
The backward pass visits newest to oldest, the forward pass oldest to newest.
Our default base is gamma*I, where gamma = (s'y)/(y'y) uses the newest pair;
an empty history uses gamma=1. This is the standard curvature scaling.
See [Yudong Chen, Lecture 23, Algorithms 1-2](https://pages.cs.wisc.edu/~yudongchen/cs726_sp24/Lecture_23_L-BFGS.pdf), pages 2-3,
for the algorithmic reference.

Use a_i for the recursion coefficient, so it is not confused with the
line-search step alpha. If ell pairs are retained, numbered 1 through ell
from oldest to newest, the operations are:

$$q\leftarrow g_k.$$

For i = ell, ..., 1:

$$a_i\leftarrow\rho_i s_i^Tq,\qquad q\leftarrow q-a_iy_i.$$

Apply the simple base:

$$r\leftarrow\gamma q.$$

For i = 1, ..., ell:

$$\beta_i\leftarrow\rho_i y_i^Tr,\qquad
r\leftarrow r+s_i(a_i-\beta_i).$$

The result is Hk*gk. Negate it for the search direction:

$$p_k=-r.$$

Wolfe then selects the step alpha for x_new = x + alpha*p.

## Why the loops equal a matrix update: one pair

This can be checked algebraically without constructing a matrix in the
solver. Let s, y, rho describe one pair, and let Hbase be the chosen base.
The backward pass gives

$$a=\rho s^Tg,\qquad q=g-\rho y(s^Tg)
=(I-\rho ys^T)g.$$

Base multiplication gives r0 = Hbase*q. The forward pass gives

$$\begin{aligned}
r
&=r_0+s(a-\rho y^Tr_0)\\
&=(I-\rho sy^T)r_0+sa\\
&=(I-\rho sy^T)H_{base}(I-\rho ys^T)g
+\rho ss^Tg\\
&=\left[(I-\rho sy^T)H_{base}(I-\rho ys^T)
+\rho ss^T\right]g.
\end{aligned}$$

The bracket is exactly the inverse BFGS update. Nested updates explain the
reverse order of the two loops. Tests compare the vector calculation with
small explicit matrices after several insertions, including after eviction.
The dense matrices exist only in the test oracle.

## Work through the first observed pair

The shared first step supplies

$$s=(-0.25,-1.125),\quad y=(-0.25,-10.125),\quad
g_1=(1.75,-1.125).$$

Compute the inner products:

$$s^Ty=0.0625+11.390625=11.453125,$$
$$y^Ty=0.0625+102.515625=102.578125,$$
$$s^Tg_1=(-0.25)(1.75)+(-1.125)(-1.125)
=-0.4375+1.265625=0.828125.$$

Therefore

$$\rho=\frac{1}{11.453125}=\frac{64}{733}\approx0.087312415,$$
$$\gamma=\frac{11.453125}{102.578125}
=\frac{733}{6565}\approx0.111652704,$$
$$a=\rho(0.828125)=\frac{53}{733}\approx0.072305593.$$

Subtract a*y coordinate by coordinate:

$$q=\begin{bmatrix}
1.75-a(-0.25)\\-1.125-a(-10.125)
\end{bmatrix}
\approx\begin{bmatrix}1.768076398\\-0.392905866\end{bmatrix}.$$

Scale the two coordinates:

$$r_0=\gamma q\approx
\begin{bmatrix}0.197410510\\-0.043869002\end{bmatrix}.$$

The second-loop coefficient is

$$\beta=\rho\left[(-0.25)(0.197410510)
+(-10.125)(-0.043869002)\right]\approx0.034472777.$$

Finally,

$$r=r_0+s(a-\beta)\approx
\begin{bmatrix}0.187952306\\-0.086430921\end{bmatrix},$$

so the new L-BFGS direction is

$$p=-r\approx(-0.187952306,0.086430921).$$

This differs from the full BFGS direction because full BFGS started from I,
while this L-BFGS calculation starts from gamma*I. With `scaling=:identity`
and no pairs discarded, L-BFGS agrees with full BFGS up to floating-point
rounding. Keeping m at least n alone does not ensure that no pairs are
discarded: the number of accepted updates can exceed the dimension.

## What the tested demo shows

All methods below use the same objective, start, Euclidean gradient tolerance
1e-6, strong Wolfe constants c1=1e-4 and c2=0.9, and alpha_max=1024. The
default maximum is 1000 updates. Results were obtained with Julia 1.12.7;
small numerical differences across machines are possible.

| Quadratic method | Updates | Function calls | Gradient calls | Final gradient norm |
|---|---:|---:|---:|---:|
| GD with Wolfe | 37 | 113 | 38 | 7.173894e-7 |
| Full BFGS | 4 | 8 | 5 | 1.666077e-8 |
| L-BFGS, m=1 | 13 | 21 | 14 | 9.519185e-7 |
| L-BFGS, m=5 | 9 | 13 | 10 | 1.145951e-7 |
| L-BFGS, m=20, identity base | 4 | 8 | 5 | 1.666077e-8 |

The m=1 run inserted 13 pairs over its lifetime but retained only one. The
m=5 run inserted nine and retained five. All these runs had zero skipped
pairs and zero resets.

On the additional two-dimensional Rosenbrock check, from (-1.2,1):

| Method | Updates | Function calls | Gradient calls | Final gradient norm |
|---|---:|---:|---:|---:|
| Full BFGS | 34 | 55 | 36 | 6.149654e-8 |
| L-BFGS, m=5 | 35 | 65 | 47 | 7.305023e-8 |

Both reached points close to (1,1). L-BFGS retained only five pairs after
35 updates. The full extended-Rosenbrock benchmark is still a separate task.

![Convergence and bounded pair history](../results/figures/06_lbfgs_comparison.png)

The left panel compares gradient norms on the quadratic. The right panel
shows the retained pair count during the Rosenbrock run. Once five pairs
are stored, each new safe pair replaces the oldest. The flat line is a
storage limit, not a claim that curvature information stops changing.

More history did help between m=1 and m=5 on this one quadratic. This is
not evidence that larger m always wins, or that m=5 is the best setting.
The condition-number study in the proposal is needed to answer that question.

## Why the shared search cap is now 1024

The original cap of 64 was sufficient for the earlier examples. With a
curvature-scaled L-BFGS direction on Rosenbrock, the fourth search needs
more expansion: a multiplier of 256 is accepted. With the old cap the run
stopped with status `:alpha_max`, correctly reporting failure.

The new demo supplies alpha_max=1024 to EVERY method. The L-BFGS solver also
uses 1024 as its default. Earlier 04 and 05 files are unchanged. This change
widened the search interval; the tolerance and Wolfe inequalities are unchanged.
A regression test checks both the correctly reported failure with cap 64
and convergence with the larger default.

The multiplier is not the distance moved:

$$\|x_{k+1}-x_k\|_2=\alpha_k\|p_k\|_2.$$

If p is short because of scaling, a large alpha can still produce a moderate
move. A larger cap does not guarantee every future search will succeed;
failure statuses and search budgets remain part of the solver.

## Memory and computational cost

Ignoring the objective and gradient callbacks, full BFGS uses O(n^2) work
and storage. L-BFGS uses O(m*n) work for its two-loop product and O(m*n+n)
storage. Vector-list eviction shifts O(m) references, within that bound.

| Main numerical arrays | Float64 entries | Payload bytes |
|---|---:|---:|
| One full BFGS matrix | n^2 | 8*n^2 |
| Up to m L-BFGS s/y pairs | 2*m*n | 16*m*n |

For n=10,000 and m=10, those payloads are 800 MB and 1.6 MB, respectively
(decimal MB). This is an illustrative array calculation, not a measurement
of peak process memory or total allocations. Rho values, headers, temporary
vectors, other state and callback allocations add memory.

For the two-dimensional demo, m=5 need not save memory: its s/y payload can
be 20 numbers versus four matrix entries. The large-dimension experiments
will demonstrate the intended advantage when m is small relative to n.

Set `store_history=false` for memory experiments in all solvers. Otherwise,
storing every point and direction introduces O(n*iterations) teaching history
that obscures the intended solver comparison.

## Safeguards and validation

Pairs must have resolved positive curvature and finite positive rho/gamma.
Unsafe pairs do not displace existing history. If a direction is nonfinite
or fails the descent test, the solver clears history and retries with -g.
Counters expose skips and resets. Failed trial points are never applied.
Only `:converged` means the gradient tolerance was met; for general nonconvex
objectives that indicates approximate stationarity.

All 121 tests passed:

* 23 check history capacity, chronological eviction, owned copies, rejected
  pairs, clearing and parameter errors.
* 39 compare the two-loop recursion with independently constructed dense
  matrices, using both base scalings and retained windows after eviction.
* 47 check solver behavior, Wolfe inequalities, agreement with full BFGS
  when all pairs and the identity base are used, counters and error paths.
* 12 check known minimizers, a 100-dimensional diagonal problem with m=3,
  memory limits, and the Rosenbrock search-cap regression.

## Run this milestone

Copy all new files directly into your existing capstone/ directory. Keep
the working 02, 03, 04 and 05 scripts beside them. No additional packages
are needed. The solver itself depends only on 04_wolfe_line_search.jl; the
demo and tests load earlier solvers for comparisons.

| File | Purpose |
|---|---|
| 06_lbfgs.jl | Bounded history, two-loop product and L-BFGS solver |
| 06_lbfgs_demo.jl | Numerical comparison and one-pair calculation |
| 06_lbfgs_tests.jl | Independent mathematical and numerical checks |
| 06_lbfgs_notes.md | This explanation |
| 06_lbfgs_comparison.png | Convergence and retained-history figure |
| 06_lbfgs_expected_output.txt | Reference demonstration output |

Run these in Terminal:

```bash
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/06_lbfgs_tests.jl"
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/06_lbfgs_demo.jl"
```

Absolute paths and @__DIR__ inside the includes make these independent of
the current working directory.

Before proceeding, be able to explain what m means, why the two loops run
in opposite orders, why a positive gamma matters, and why L-BFGS can need
more iterations while saving memory on large problems.

Next: reproducible experiments on controlled ill-conditioned quadratics and
extended Rosenbrock. Vary n, condition number kappa and history size m;
compare convergence, updates, evaluations, warmed-up timing and memory with
consistent stopping criteria and line-search settings. Report failures as
failures, and distinguish measured memory from theoretical array payloads.
