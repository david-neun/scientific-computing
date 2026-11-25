using LinearAlgebra

# Matrix defining the quadratic objective.
A = [1.0 0.0;
     0.0 9.0]

# Objective function: f(x) = (1/2) xᵀAx.
f(x) = 0.5 * dot(x, A * x)

# Analytical gradient, since A is symmetric.
gradient(x) = A * x

# Starting point and step size.
x = [2.0, 1.0]
α = 0.1

# Calculate one gradient-descent step.
g = gradient(x)
x_new = x - α * g

# Inspect the results.
@show f(x)
@show g
@show x_new
@show f(x_new)
@show norm(gradient(x_new))