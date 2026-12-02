using LinearAlgebra
using Printf

# Load the existing quadratic example and the new step-selection rule.
for filename in ("02_gradient_descent.jl", "03_line_search.jl")
    local source_file = joinpath(@__DIR__, filename)
    isfile(source_file) || error("Missing file: $source_file\nSave the 02 and 03 Julia scripts directly inside capstone/.")
    include(source_file)
end

"""
    gradient_descent_armijo(f, grad, x0; tol=1e-6, maxiter=1000,
                           alpha0=1.0, rho=0.5, c1=1e-4,
                           max_backtracks=50, store_history=true)

Gradient descent with a fresh Armijo backtracking search at every iteration.
The gradient-norm stopping rule and result fields follow 02_gradient_descent.jl.
steps[k] is the accepted step from points[k] to points[k+1].

Status :maxiter means the optimizer exhausted its update budget.
Status :max_backtracks means one line search exhausted its retry budget.
Status :stalled means rounding prevented movement. Only :converged means
the gradient tolerance was reached (stationarity, not a global guarantee).

Function/gradient call counts include initialization. Trial values from the
line search are reused. Set store_history=false for memory comparisons.
"""
function gradient_descent_armijo(
    f, grad, x0::AbstractVector{<:Real};
    tol::Real=1e-6,
    maxiter::Integer=1000,
    alpha0::Real=1.0,
    rho::Real=0.5,
    c1::Real=1e-4,
    max_backtracks::Integer=50,
    store_history::Bool=true,
)
    check_armijo_parameters(alpha0, rho, c1, max_backtracks)
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive."))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative."))
    isempty(x0) && throw(ArgumentError("x0 must not be empty."))
    x = Float64.(x0)
    all(isfinite, x) || throw(ArgumentError("x0 must contain finite values."))

    fx = f(x)
    g = grad(x)
    f_calls = 1
    g_calls = 1
    gnorm = Inf
    iterations = 0
    status = :maxiter
    total_backtracks = 0
    points = Vector{Float64}[]
    values = Float64[]
    gradient_norms = Float64[]
    steps = Float64[]

    for k in 0:maxiter
        fx isa Real || throw(ArgumentError("f(x) must return a real number."))
        g isa AbstractVector{<:Real} || throw(ArgumentError("grad(x) must return a real vector."))
        length(g) == length(x) || throw(DimensionMismatch("grad(x) and x must have the same length."))
        gnorm = norm(g)
        isfinite(fx) && all(isfinite, g) && isfinite(gnorm) ||
            error("Nonfinite objective or gradient at iteration $k. Inspect the objective and gradient.")

        iterations = k
        if store_history
            push!(points, copy(x))
            push!(values, fx)
            push!(gradient_norms, gnorm)
        end

        if gnorm <= tol
            status = :converged
            break
        elseif k == maxiter
            status = :maxiter
            break
        end

        # Direction: steepest descent. Distance: selected by line search.
        p = -g
        search = armijo_backtracking(f, x, p; fx, g, alpha0, rho, c1, max_backtracks)
        f_calls += search.evaluations
        total_backtracks += search.backtracks

        if search.status != :accepted
            status = search.status
            break
        end

        x = search.x
        fx = search.value  # Already evaluated by the line search.
        g = grad(x)
        g_calls += 1
        store_history && push!(steps, search.alpha)
    end

    return (; x, value=fx, gradient_norm=gnorm, iterations, status,
              f_calls, g_calls, total_backtracks, points, values,
              gradient_norms, steps)
end

function run_line_search_demo()
    problem = quadratic_example()
    x0 = problem.x0
    g0 = problem.grad(x0)
    first_search = armijo_backtracking(problem.f, x0, -g0;
                                      fx=problem.f(x0), g=g0, store_trials=true)

    println("First line search: x = [2, 1], direction = [-2, -9]")
    @printf("%9s %15s %15s %10s\n", "alpha", "trial f", "Armijo bound", "decision")
    for trial in first_search.trials
        @printf("%9.3f %15.6f %15.6f %10s\n", trial.alpha, trial.value,
                trial.bound, trial.accepted ? "ACCEPT" : "reject")
    end
    println("Accepted point: ", first_search.x)

    # Count actual objective/gradient evaluations for the fixed-step baseline.
    fixed_f_calls = Ref(0)
    fixed_g_calls = Ref(0)
    counted_f = x -> (fixed_f_calls[] += 1; problem.f(x))
    counted_grad = x -> (fixed_g_calls[] += 1; problem.grad(x))
    fixed = gradient_descent(counted_f, counted_grad, x0; store_history=false)
    automatic = gradient_descent_armijo(problem.f, problem.grad, x0)

    println("\nSame quadratic, starting point, tolerance and iteration limit:")
    @printf("%-20s %8s %9s %9s %14s %14s\n", "method", "updates", "f calls", "g calls", "norm(grad)", "status")
    @printf("%-20s %8d %9d %9d %14.6e %14s\n", "Fixed alpha = 0.1",
            fixed.iterations, fixed_f_calls[], fixed_g_calls[], fixed.gradient_norm, string(fixed.status))
    @printf("%-20s %8d %9d %9d %14.6e %14s\n", "Armijo backtracking",
            automatic.iterations, automatic.f_calls, automatic.g_calls,
            automatic.gradient_norm, string(automatic.status))
    println("First accepted step sizes: ", automatic.steps[1:min(8, length(automatic.steps))])
    println("Final point: ", automatic.x)
    @printf("Final objective: %.6e\n", automatic.value)
    println("Compare both updates and evaluations: fewer updates need not mean less work.")
    println("This implements Armijo decrease. The Wolfe curvature condition comes next.")
    return (; fixed, automatic, first_search)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_line_search_demo()
end
