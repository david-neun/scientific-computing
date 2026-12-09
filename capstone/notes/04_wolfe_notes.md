# Strong Wolfe line search: preparing for BFGS

Armijo backtracking already gives us sufficient decrease. The new milestone
also checks the slope along the search direction. The implementation is a
bracketing-and-zoom strong Wolfe search; zoom uses bisection for clarity.

## Keep the direction fixed during one search

At the current point $x$, let $g=\nabla f(x)$ and choose a descent direction
$p$, meaning $g^Tp<0$. Gradient descent uses $p=-g$. Later BFGS will supply
its own descent direction to this same line-search function.

Define the one-variable function

$$\phi(\alpha)=f(x+\alpha p).$$

Using the chain rule coordinate by coordinate gives

$$\phi'(\alpha)=\sum_i\frac{\partial f}{\partial x_i}(x+\alpha p)\,p_i
=\nabla f(x+\alpha p)^Tp.$$

This is a directional slope. It is not the gradient norm, and it is not a
second derivative. The curvature condition compares this slope at two points.

## The two acceptance tests

The strong Wolfe conditions require both

$$\underbrace{\phi(\alpha)\le\phi(0)+c_1\alpha\phi'(0)}_{\text{Armijo sufficient decrease}}$$

and

$$\underbrace{|\phi'(\alpha)|\le c_2|\phi'(0)|}_{\text{strong curvature}},
\qquad 0<c_1<c_2<1.$$

We use $c_1=10^{-4}$ and $c_2=0.9$. The second test bounds the slope's
magnitude at the trial point, including after crossing the line minimum.
It permits an interval of steps; it does not seek the exact line minimum.

Ordinary Wolfe uses the one-sided condition
$\phi'(\alpha)\ge c_2\phi'(0)$. Strong Wolfe adds the other side through
the absolute value. Our new code implements **strong** Wolfe.

## Calculate the slopes for our quadratic

At $x=(2,1)$ we have $g=(2,9)$ and $p=(-2,-9)$. Therefore

$$\phi(\alpha)=\frac12\left[(2-2\alpha)^2+9(1-9\alpha)^2\right].$$

Differentiate each square using the chain rule:

$$\begin{aligned}
\phi'(\alpha)
&=\frac12\left[2(2-2\alpha)(-2)+9\cdot2(1-9\alpha)(-9)\right]\\
&=-2(2-2\alpha)-81(1-9\alpha)\\
&=-4+4\alpha-81+729\alpha\\
&=-85+733\alpha.
\end{aligned}$$

In particular,

$$\phi'(0)=-85,\qquad c_2|\phi'(0)|=0.9\cdot85=76.5.$$

Thus the strong curvature test is

$$|-85+733\alpha|\le76.5.$$

For a tiny trial $\alpha=0.001$,

$$\phi'(0.001)=-85+733(0.001)=-85+0.733=-84.267.$$

Its magnitude is $84.267>76.5$, so curvature fails. But Armijo passes:

$$\begin{aligned}
\phi(0.001)
&=6.5-85(0.001)+366.5(0.001)^2\\
&=6.5-0.085+0.0003665\\
&=6.4153665\\
&\le6.5-0.0085(0.001)=6.4999915.
\end{aligned}$$

This is the gap in Armijo alone: it accepts this very short move, although
the directional slope is still close to its initial value.

For the previously accepted trial $\alpha=0.125$,

$$\phi'(0.125)=-85+733(0.125)=-85+91.625=6.625.$$

Now $|6.625|\le76.5$. Armijo also passes, so this step satisfies both tests.

The complete interval satisfying strong curvature in this example follows by
solving the two-sided inequality:

$$\begin{aligned}
-76.5&\le-85+733\alpha\le76.5,\\
8.5&\le733\alpha\le161.5,\\
\frac{8.5}{733}&\le\alpha\le\frac{161.5}{733}.
\end{aligned}$$

Numerically this is approximately $[0.0115962,\;0.2203274]$; both tests hold
throughout this interval for this particular quadratic and direction.

![Strong Wolfe conditions](../results/figures/04_wolfe_conditions.png)

In the left panel, the green area below the dashed Armijo bound contains
objective values that pass sufficient decrease. In the right panel, the
green horizontal band marks the permitted directional slopes. The tiny
trial passes the objective check but misses the slope band.

## Why bracketing and zoom are needed

If the objective is too high, a shorter step can help. If the objective has
decreased but the slope remains too negative, we may need to go farther.
Repeated halving cannot solve that second situation.

The bracketing phase tests growing step sizes until it accepts one or finds
an interval suitable for zoom. Zoom then tests midpoints and updates the
endpoints using objective values and directional slopes. The endpoint labels
`lo` and `hi` describe algorithmic roles; they can be in reversed numerical
order, which the code and tests explicitly handle.

The demo includes two searches from the same point, with different initial
trial sizes:

| Initial trial | Trials | Accepted alpha |
|---:|---|---:|
| 1 | 1, 0.5, 0.25, 0.125 | 0.125 |
| 0.001 | 0.001, 0.002, 0.004, 0.008, 0.016 | 0.016 |

The first search brackets and zooms. The second expands until curvature
passes. All trial points within each search use the same starting point and
direction. Only an accepted trial becomes an optimizer iterate.

## Why this matters for BFGS

After an accepted step, define

$$s=x_{k+1}-x_k=\alpha p,\qquad y=g_{k+1}-g_k.$$

$s$ records the move and $y$ records how the gradient changed. These are the
curvature observations that BFGS and L-BFGS use. Their positive-curvature
condition is $s^Ty>0$.

To see how Wolfe supplies it, let $d_0=g_k^Tp<0$ and
$d_1=g_{k+1}^Tp$. Strong Wolfe implies ordinary Wolfe:

$$d_1\ge-c_2|d_0|=c_2d_0,$$

because $|d_0|=-d_0$ for a descent direction. Then

$$\begin{aligned}
s^Ty
&=(\alpha p)^T(g_{k+1}-g_k)\\
&=\alpha(g_{k+1}^Tp-g_k^Tp)\\
&=\alpha(d_1-d_0)\\
&\ge\alpha(c_2d_0-d_0)\\
&=\alpha(c_2-1)d_0\\
&>0.
\end{aligned}$$

The final sign follows because $\alpha>0$, $c_2-1<0$, and $d_0<0$.
Starting with a positive definite approximation, the BFGS update preserves
positive definiteness under this condition in exact arithmetic. Our later
BFGS implementation will also check curvature numerically.

For the first accepted step here,

$$s=(1.75,-0.125)-(2,1)=(-0.25,-1.125),$$

$$y=(1.75,-1.125)-(2,9)=(-0.25,-10.125),$$

$$s^Ty=(-0.25)(-0.25)+(-1.125)(-10.125)
=0.0625+11.390625=11.453125>0.$$

## Files and commands

Put the new `04_*.jl` files directly inside the existing `capstone/` folder.
Keep the working `02_gradient_descent.jl`, `03_line_search.jl`, and
`03_gradient_descent_linesearch.jl` beside them. Julia standard libraries
are sufficient for this milestone.

| File | Purpose |
|---|---|
| `04_wolfe_line_search.jl` | Reusable strong Wolfe search with bracketing and zoom |
| `04_gradient_descent_wolfe.jl` | Solver, two search demonstrations, and comparison |
| `04_wolfe_line_search_tests.jl` | Numerical and failure-path tests |

```bash
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/04_gradient_descent_wolfe.jl"
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/04_wolfe_line_search_tests.jl"
```

The observed comparison, using the same quadratic, starting point, and
gradient tolerance $10^{-6}$, is:

| Method | Updates | Objective calls | Gradient calls | Final gradient norm |
|---|---:|---:|---:|---:|
| Fixed alpha=0.1 | 138 | 139 | 139 | 9.693850e-7 |
| Armijo | 37 | 113 | 38 | 7.173894e-7 |
| Strong Wolfe | 37 | 113 | 38 | 7.173894e-7 |

The extra condition does not promise fewer iterations. For this example,
Armijo's chosen steps already satisfy strong Wolfe with $c_2=0.9$.

All 76 tests passed with Julia 1.12.7: 54 for the line search and 22 for its
gradient-descent caller. They cover expansion, zoom, reversed endpoints,
a Rosenbrock search direction, positive curvature pairs, independent
inequality checks, call counts, nonfinite trials, and bounded failure.
The complete extended-Rosenbrock benchmark remains a later task.

The search has explicit step and iteration limits. Failed searches return
alpha=0 and the unchanged starting state; the solver checks status before
moving. Invalid inputs and callback programming errors raise exceptions.
Only `:converged` means the solver's gradient tolerance was reached.

Set `store_history=false` when comparing optimizer memory. Debug traces and
stored paths are teaching aids, not part of L-BFGS's limited-memory state.

## References and next milestone

- Nocedal and Wright, *Numerical Optimization*, 2nd ed., Algorithms 3.5 and 3.6.
- [SciPy's official line-search documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.line_search.html) identifies these algorithms and the strong Wolfe conditions. No SciPy code or package is used in this Julia implementation.
- [Notre Dame: Descent and Globalization](https://ndcbe.github.io/optimization/notebooks/6/globalization/) explains the line-search conditions.

Next: implement full BFGS using this line search, then L-BFGS's two-loop
recursion and limited history. The capstone's conditioning-versus-memory
experiments and report follow those implementations.
