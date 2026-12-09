# Full BFGS: learning a search direction from gradient changes

Milestone 04 is now verified on your Mac: 54 line-search tests and 22
gradient-descent tests passed. Both Wolfe conditions held at the accepted
step, and all recorded curvature pairs satisfied s'y > 0.

The next addition is full BFGS, implemented in Julia using Base and
LinearAlgebra. It reuses the working strong Wolfe search. Optim.jl is not
used by this implementation.

## What your Wolfe output means

At x0 = (2,1), our objective and gradient are

$$f(x)=\frac12(x_1^2+9x_2^2),\qquad \nabla f(x)=(x_1,9x_2).$$

The initial gradient is g0 = (2,9), and the descent direction is p0 = (-2,-9).
Along that fixed direction,

$$\phi(\alpha)=6.5-85\alpha+366.5\alpha^2,\qquad
\phi'(\alpha)=-85+733\alpha.$$

The strong curvature bound is 0.9 times 85, or 76.5.

* At alpha = 0.125, the slope is -85 + 733(0.125) = 6.625. Its magnitude
  is below 76.5, and Armijo also passes, so the step is accepted.
* At alpha = 0.001, the slope is -84.267. Armijo passes but curvature fails:
  the slope is still too close to the initial slope. The search expands.
* At alpha = 0.016, the slope is -73.272, so curvature passes as well.
* `not checked` means the gradient evaluation was unnecessary because that
  trial had already failed Armijo. It is not an error.

Armijo and Wolfe both took 37 updates in this example. The extra Wolfe test
did not change the accepted steps for this particular run. It gives the
curvature property needed by the BFGS update; it does not promise fewer
gradient-descent updates.

## What changes in BFGS

Gradient descent chooses its direction using only the current gradient:

$$p_k=-g_k.$$

Newton's method also uses the Hessian to account for curvature:

$$\nabla^2 f(x_k)p_k=-g_k.$$

BFGS instead maintains a matrix Hk that approximates the INVERSE Hessian:

$$H_k\approx[\nabla^2 f(x_k)]^{-1},\qquad p_k=-H_kg_k.$$

The notation H in this code always means the inverse-Hessian approximation.
We never compute or invert the true Hessian. Wolfe chooses alpha, and then

$$x_{k+1}=x_k+\alpha_kp_k.$$

Initially H0 = I, so the first direction is exactly the gradient-descent
direction. After the first accepted step, BFGS learns from what changed.

## The information in one accepted step

Define

$$s_k=x_{k+1}-x_k,\qquad y_k=g_{k+1}-g_k.$$

Here s is the change in position and y is the change in gradient. For a
quadratic with constant Hessian A, g(x)=Ax-b, so

$$y_k=(Ax_{k+1}-b)-(Ax_k-b)=A(x_{k+1}-x_k)=As_k.$$

Thus an inverse-Hessian approximation should reproduce this new observation:

$$H_{k+1}y_k=s_k.$$

This is the inverse secant equation. It specifies how the matrix acts on one
vector, not every vector. One observation does not determine the whole matrix.

For the first accepted step in our example,

$$x_0=(2,1),\qquad x_1=(1.75,-0.125),$$
$$g_0=(2,9),\qquad g_1=(1.75,-1.125).$$

Subtract coordinate by coordinate:

$$s_0=(1.75-2,-0.125-1)=(-0.25,-1.125),$$
$$y_0=(1.75-2,-1.125-9)=(-0.25,-10.125).$$

Their inner product is

$$s_0^Ty_0=(-0.25)(-0.25)+(-1.125)(-10.125)
=0.0625+11.390625=11.453125>0.$$

## The inverse BFGS update

Set rho = 1/(s'y). The update is

$$H_{k+1}=(I-\rho sy^T)H_k(I-\rho ys^T)+\rho ss^T.$$

The formula uses the previous matrix and the two observed vectors. To see
why it satisfies the inverse secant equation, first calculate

$$ (I-\rho ys^T)y=y-\rho y(s^Ty)=y-y=0.$$

Multiplying the update by y therefore gives

$$H_{k+1}y=(I-\rho sy^T)H_k0+\rho s(s^Ty)=s.$$

Positive curvature also preserves positive definiteness in exact arithmetic.
Write V = I-rho*s*y'. For any nonzero vector z,

$$z^TH_{k+1}z=(V^Tz)^TH_k(V^Tz)+\rho(s^Tz)^2.$$

Both terms are nonnegative when Hk is positive definite and rho > 0. They
cannot both vanish: s'z = 0 would imply V'z = z, making the first term
strictly positive for nonzero z. Thus H(k+1) is positive definite, and

$$g^T(-H_{k+1}g)=-g^TH_{k+1}g<0$$

for any nonzero gradient. The proposed direction is a descent direction.

The Wolfe condition supplies the required sign because, with a descent
direction p and alpha > 0,

$$s^Ty=\alpha p^T(g_{k+1}-g_k)
\ge\alpha(c_2-1)g_k^Tp>0.$$

The final product is positive: alpha > 0, c2-1 < 0, and gk'p < 0.

## Implement the formula without cubic work

Directly multiplying the three dense matrices in V*H*V' would cost O(n^3).
Expand the product instead:

$$H_{k+1}=H_k-\rho sy^TH_k-\rho H_kys^T
+\rho^2s(y^TH_ky)s^T+\rho ss^T.$$

Since Hk is symmetric, define v = Hk*y. Then y'Hk = v', giving

$$H_{k+1}=H_k+
\frac{1+y^TH_ky/(s^Ty)}{s^Ty}ss^T
-\frac{vs^T+sv^T}{s^Ty}.$$

Computing v takes O(n^2), and each outer product has n^2 entries. The code
fills one triangle of the result and mirrors it, preserving stored symmetry.
There is no matrix inversion, dense matrix-matrix product, or Hessian
factorization in the solver's update. Small dense factorizations appear only
in independent tests of positive definiteness.

For H0 = I and the first pair above, rho = 64/733 and v = y. The result is

$$H_1=\frac{1}{537289}
\begin{bmatrix}560617&-576\\-576&59713\end{bmatrix}
\approx\begin{bmatrix}1.043418&-0.001072\\-0.001072&0.111138\end{bmatrix}.$$

The exact inverse Hessian of this teaching quadratic is diag(1,1/9). H1 is
already close to it. The solver did not use that exact matrix to obtain H1.

At x1, the two methods now propose different directions:

$$p_1^{GD}=(-1.75,1.125),$$
$$p_1^{BFGS}=-H_1g_1\approx(-1.827188,0.126906).$$

The second coordinate has greater curvature. BFGS reduces the excessive
motion in that coordinate while continuing toward the minimum in the first.

## What the demonstration produced

All methods use the same quadratic, x0 = (2,1), Euclidean gradient tolerance
1e-6, and maximum of 1000 updates. Counts below were obtained with Julia
1.12.7. Small numerical differences across machines are possible.

| Method | Updates | Function calls | Gradient calls | Final gradient norm |
|---|---:|---:|---:|---:|
| Fixed alpha = 0.1 | 138 | 139 | 139 | 9.693850e-7 |
| GD with Armijo | 37 | 113 | 38 | 7.173894e-7 |
| GD with strong Wolfe | 37 | 113 | 38 | 7.173894e-7 |
| BFGS with strong Wolfe | 4 | 8 | 5 | 1.666077e-8 |

The BFGS run used four matrix updates, with no skipped updates or resets.
The first updated matrix satisfied the secant equation to about 1.2e-15 in
Euclidean residual norm.

Why four updates rather than two in a two-dimensional quadratic? The
finite-termination result requires exact line searches and exact arithmetic.
Our Wolfe search accepts a range of suitable steps; it is not an exact line
minimizer.

![Quadratic paths and gradient convergence](../results/figures/05_bfgs_comparison.png)

The left panel shows the accepted iterates on the quadratic's contours.
Straight segments connect successive iterates; they are not continuous
physical trajectories. The right panel shows the gradient norm against the
number of accepted updates, with the tolerance marked. BFGS uses the same
first step, then chooses different directions.

The additional nonlinear check uses the two-dimensional Rosenbrock function

$$f(x)=(1-x_1)^2+100(x_2-x_1^2)^2$$

from (-1.2,1). BFGS converged in 34 updates, with gradient norm about
6.15e-8 and objective about 1.89e-18. This checks nonlinear behavior; the
extended-Rosenbrock experiment for the capstone remains to be implemented.

Iteration counts alone do not establish a runtime advantage. BFGS performs
more work per update than gradient descent, and stores a full n by n matrix.
One Float64 matrix contains 8*n^2 bytes of numerical entries; temporary arrays
and other state add to peak memory. The final experiments must measure work
and memory consistently. Disable history in every solver for those measurements.

## Numerical safeguards and tests

The matrix update requires positive curvature that is resolved relative to
the lengths of s and y. It skips an unsafe pair rather than dividing by an
unreliable denominator. It also skips an update that would produce nonfinite
entries. The previous matrix remains available. An already accepted Wolfe
step is still kept.

If rounding makes the proposed direction non-descent, the solver resets H to
I and tries steepest descent. This is a numerical safeguard, not a claim
that a mathematical BFGS update should lose positive definiteness.

Both behaviors are reported through counters. Callback errors stay visible;
there is no catch-all that silently converts a bug into success. A failed
line search leaves the current iterate unchanged. Only `:converged` means
the gradient norm met the tolerance. For a general nonconvex function, that
is a stationarity test, not a global-minimum guarantee.

All 69 tests passed with Julia 1.12.7:

* 20 check the inverse update: the secant equation, symmetry, positive
  definiteness, an independent factored formula, scaling, and unsafe pairs.
* 41 check the solver: Wolfe inequalities, actual evaluation counts, reused
  gradient buffers, input validation, history controls, budgets and failures.
* 8 check independently known minimizers of a coupled SPD quadratic and
  the nonlinear Rosenbrock function.

## Files and commands

Copy the new files directly into your existing capstone/ directory beside
the working 02, 03 and 04 scripts. Standard libraries are sufficient.

| File | Purpose |
|---|---|
| 05_bfgs.jl | Inverse update and full BFGS solver |
| 05_bfgs_demo.jl | Comparison and first-update explanation |
| 05_bfgs_tests.jl | Independent numerical tests |
| 05_bfgs_notes.md | This explanation |
| 05_bfgs_comparison.png | Paths and convergence figure |
| 05_bfgs_expected_output.txt | Reference demonstration output |

Run in Terminal, not at the julia> prompt:

```bash
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/05_bfgs_tests.jl"
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/05_bfgs_demo.jl"
```

These absolute paths work from any current directory. The includes inside
the scripts use @__DIR__, so they do not depend on where Terminal started.

## Questions to answer before L-BFGS

1. Why does BFGS take the same first step as gradient descent when H0 = I?
2. What do s and y measure, and why do we want H_new*y = s?
3. Why does positive s'y matter for the next direction?
4. Why is a full matrix expensive when n is large?

The next milestone is L-BFGS: keep only m recent (s,y) pairs and apply the
inverse approximation to the gradient using the two-loop recursion. That
reduces the solver's storage and direction computation to O(m*n), preparing
the capstone experiment on history size m and condition number kappa.
