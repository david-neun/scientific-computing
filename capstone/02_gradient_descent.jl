using LinearAlgebra
using Printf

"""
    gradient_descent(f, grad, x0; alpha=0.1, tol=1e-6, maxiter=1000,
                     store_history=true)

Minimize a differentiable real-valued function with a fixed positive step size.
The stopping rule is norm(grad(x)) <= tol. On a nonconvex problem this detects
an approximately stationary point, which need not be a minimum.

Returns the final point, objective, gradient norm, number of updates, and status.
Status is :converged, :maxiter, or :stalled. Invalid inputs and nonfinite
calculations raise an explanatory error instead of reporting success.

History is for teaching and plotting. Use store_history=false when comparing
solver memory: storing all iterates adds O(n * iterations) memory.
"""
function gradient_descent(
    f, grad, x0::AbstractVector{<:Real};
    alpha::Real=0.1,
    tol::Real=1e-6,
    maxiter::Integer=1000,
    store_history::Bool=true,
)
    isfinite(alpha) && alpha > 0 ||
        throw(ArgumentError("alpha must be finite and positive."))
    isfinite(tol) && tol > 0 ||
        throw(ArgumentError("tol must be finite and positive."))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative."))
    isempty(x0) && throw(ArgumentError("x0 must not be empty."))

    # Work with a fresh floating-point vector, preserving the caller's x0.
    x = Float64.(x0)
    all(isfinite, x) || throw(ArgumentError("x0 must contain finite values."))

    points = Vector{Float64}[]
    values = Float64[]
    gradient_norms = Float64[]
    fx = NaN
    gnorm = Inf
    iterations = 0
    status = :maxiter

    # k counts completed updates: k=0 is the starting point.
    for k in 0:maxiter
        all(isfinite, x) ||
            error("Nonfinite point at iteration $k. Check alpha and the objective.")

        fx = f(x)
        g = grad(x)  # Recompute the gradient at the CURRENT point.
        fx isa Real || throw(ArgumentError("f(x) must return a real number."))
        g isa AbstractVector{<:Real} ||
            throw(ArgumentError("grad(x) must return a real vector."))
        length(g) == length(x) ||
            throw(DimensionMismatch("grad(x) and x must have the same length."))

        gnorm = norm(g)
        isfinite(fx) && all(isfinite, g) && isfinite(gnorm) ||
            error("Nonfinite objective or gradient at iteration $k. Check alpha and the objective.")

        if store_history
            push!(points, copy(x))
            push!(values, fx)
            push!(gradient_norms, gnorm)
        end
        iterations = k

        if gnorm <= tol
            status = :converged
            break
        elseif k == maxiter
            status = :maxiter
            break
        end

        # The entire mathematical update is this one line.
        x_next = x - alpha * g

        if x_next == x
            status = :stalled  # Rounding prevents further movement.
            break
        end
        x = x_next
    end

    return (; x, value=fx, gradient_norm=gnorm, iterations, status,
              points, values, gradient_norms)
end

# The same quadratic as 01_quadratic.jl, packaged for reuse by the viewer.
function quadratic_example()
    A = [1.0 0.0; 0.0 9.0]
    f = x -> 0.5 * dot(x, A * x)
    grad = x -> A * x
    x0 = [2.0, 1.0]
    return (; A, f, grad, x0)
end

function run_gradient_descent_demo(; alpha=0.1)
    problem = quadratic_example()
    result = gradient_descent(problem.f, problem.grad, problem.x0; alpha)

    @printf("Fixed-step gradient descent: alpha = %.3f\n", alpha)
    @printf("%4s %13s %13s %13s %13s\n", "k", "x1", "x2", "f(x)", "norm(grad)")
    for k in 0:min(5, result.iterations)
        x = result.points[k + 1]  # Julia indices start at 1; iterations start at 0.
        @printf("%4d %13.6f %13.6f %13.6e %13.6e\n",
                k, x[1], x[2], result.values[k + 1], result.gradient_norms[k + 1])
    end
    println("\nStatus: ", result.status)
    println("Completed updates: ", result.iterations)
    println("Final point: ", result.x)
    @printf("Final objective: %.6e\n", result.value)
    @printf("Final gradient norm: %.6e\n", result.gradient_norm)
    if result.status != :converged
        println("The tolerance was not reached. Inspect alpha and the stopping status.")
    end
    return result
end

# Run the demonstration only when this file is launched directly.
# Including it from another script loads the functions without printing a demo.
if abspath(PROGRAM_FILE) == @__FILE__
    run_gradient_descent_demo()
end
