# Choosing the step size: Armijo backtracking

The gradient chooses a direction. Line search chooses how far to move along it.
This milestone adds Armijo sufficient decrease to the working gradient-descent
baseline. The Wolfe curvature condition is a separate next milestone, before
the planned BFGS and L-BFGS implementations.

## Follow the first search by hand

Our quadratic is

$$f(x)=\frac12(x_1^2+9x_2^2).$$

At the starting point $x=(2,1)$,

$$f(x)=\frac12(2^2+9\cdot1^2)=\frac12(4+9)=6.5,$$

$$g=\nabla f(x)=(x_1,9x_2)=(2,9),\qquad p=-g=(-2,-9).$$

While the line search runs, this starting point and direction stay fixed.
Every candidate has the form

$$x+\alpha p=(2,1)+\alpha(-2,-9)=(2-2\alpha,\;1-9\alpha).$$

The objective along this line is a function of just one variable, $\alpha$:

$$\begin{aligned}
\phi(\alpha)
&=f(x+\alpha p)\\
&=\frac12\left[(2-2\alpha)^2+9(1-9\alpha)^2\right]\\
&=\frac12\left[4-8\alpha+4\alpha^2+9(1-18\alpha+81\alpha^2)\right]\\
&=\frac12\left[4-8\alpha+4\alpha^2+9-162\alpha+729\alpha^2\right]\\
&=\frac12(13-170\alpha+733\alpha^2)\\
&=6.5-85\alpha+366.5\alpha^2.
\end{aligned}$$

The search therefore explores a one-dimensional slice through the bowl.

## Require sufficient decrease

The Armijo condition is

$$f(x+\alpha p)\le f(x)+c_1\alpha g^Tp,\qquad 0<c_1<1.$$

Here $g^Tp$ is the initial slope along the chosen direction:

$$g^Tp=(2)(-2)+(9)(-9)=-4-81=-85<0.$$

The negative slope means this is a descent direction. With $c_1=10^{-4}$,

$$f(x)+c_1\alpha g^Tp=6.5+(0.0001)\alpha(-85)=6.5-0.0085\alpha.$$

Start with $\alpha=1$. If the condition fails, multiply $\alpha$ by
$\rho=0.5$ and test again. $c_1$ controls required decrease; $\rho$ controls
how much the step shrinks after rejection. They have different jobs.

| Trial alpha | Candidate point | Trial objective | Armijo upper bound | Decision |
|---:|---|---:|---:|---|
| 1 | (0, -8) | 288 | 6.4915 | Reject |
| 0.5 | (1, -3.5) | 55.625 | 6.49575 | Reject |
| 0.25 | (1.5, -1.25) | 8.15625 | 6.497875 | Reject |
| 0.125 | (1.75, -0.125) | 1.6015625 | 6.4989375 | Accept |

For example, the accepted objective is

$$\begin{aligned}
f(1.75,-0.125)
&=\frac12\left[(1.75)^2+9(-0.125)^2\right]\\
&=\frac12\left[3.0625+9(0.015625)\right]\\
&=\frac12(3.0625+0.140625)\\
&=\frac12(3.203125)\\
&=1.6015625.
\end{aligned}$$

Since $1.6015625\le6.4989375$, the trial passes.

**These are four trials for one optimizer update.** The three rejected points
do not become iterates. Only after accepting $(1.75,-0.125)$ do we recompute
the gradient and begin the next search.

![Armijo backtracking trials](../results/figures/03_armijo_first_step.png)

The dashed curve is the maximum acceptable objective for each alpha. A trial
on or below it passes. The right panel magnifies the region near acceptance.

Armijo accepts a satisfactory step; it does not compute the exact line minimum.
For this quadratic alone, we can check the exact line minimum analytically:

$$\phi'(\alpha)=-85+733\alpha=0
\quad\Longrightarrow\quad
\alpha_* =\frac{85}{733}\approx0.115962.$$

Since $\phi''(\alpha)=733>0$, this is the line minimum. The backtracking rule
accepts $0.125$ without solving this derivative equation.

## Files and commands

Keep the three new `.jl` files alongside the existing `02_gradient_descent.jl`
inside `capstone/`. This milestone uses Julia standard libraries only.

| File | Purpose |
|---|---|
| `03_line_search.jl` | Reusable Armijo step-selection function |
| `03_gradient_descent_linesearch.jl` | Solver, first-search demonstration, and fixed-step comparison |
| `03_line_search_tests.jl` | Mathematical and failure-handling checks |

From any terminal folder on the Mac whose repository location we have been using:

```bash
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/03_gradient_descent_linesearch.jl"
julia "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/03_line_search_tests.jl"
```

## Results of this experiment

Both solvers start at $(2,1)$, use gradient tolerance $10^{-6}$, and have an
iteration limit of 1000. The backtracking search starts its trials at alpha=1
at every iteration, with rho=0.5 and c1=0.0001.

| Method | Accepted updates | Objective calls | Gradient calls | Final gradient norm |
|---|---:|---:|---:|---:|
| Fixed alpha=0.1 | 138 | 139 | 139 | 9.693850e-7 |
| Armijo backtracking | 37 | 113 | 38 | 7.173894e-7 |

The first eight accepted step sizes are
`[0.125, 0.5, 0.125, 0.5, 0.125, 0.5, 0.125, 0.5]`.
The step size is selected again at each iterate.

These are measured results for this example, not a claim that Armijo is
always faster. Objective calls include rejected trials; gradient calls occur
at the initial and accepted points. There is no wall-clock timing claim.

All 57 tests passed using Julia 1.12.7. The checks include an independent
polynomial for the trial values, the Armijo condition at every accepted
update, a coupled quadratic with a known solution, evaluation counts,
nonfinite trials, iteration limits, retry limits, and rounding stagnation.

The solver reports `:converged` only when the gradient tolerance is reached.
Other stopping statuses are `:maxiter`, `:max_backtracks`, and `:stalled`.
Invalid parameters and programming errors produce informative exceptions.

History is for teaching and graphs. Use `store_history=false` during future
solver-memory comparisons so storing every iterate does not dominate memory.

## Where this fits in the capstone

We now have a fixed-step baseline and adaptive step selection using sufficient
decrease. To fulfill the planned Wolfe line search, the next addition checks
curvature along the search direction. Armijo alone does not enforce that
condition. We will then use the completed line search when implementing
BFGS and L-BFGS.

Reference: [David Bindel, Cornell CS 4220: Line search and globalization](https://www.cs.cornell.edu/courses/cs4220/2026sp/lec/2026-04-17.html),
sections on backtracking and the Armijo rule, and the curvature condition.
