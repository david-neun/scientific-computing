using LinearAlgebra
using Printf

# The 03 driver loads the working 02 baseline and Armijo implementation.
for filename in ("03_gradient_descent_linesearch.jl", "04_wolfe_line_search.jl")
    local source_file = joinpath(@__DIR__, filename)
    isfile(source_file) || error("Missing file: $source_file\nKeep the 02, 03 and 04 scripts directly inside capstone/.")
    include(source_file)
end

"""
Gradient descent with strong Wolfe line search. Reuses each accepted objective
and gradient. Only :converged means norm(grad(x)) <= tol; this is stationarity,
not a global-minimum guarantee for arbitrary functions. :maxiter is the outer
iteration limit; other failure statuses come from strong_wolfe.

steps[k] takes points[k] to points[k+1]. curvatures[k] is dot(s,y), where
s is the point change and y is the gradient change. BFGS will use this pair.
Set store_history=false during memory comparisons.
"""
function gradient_descent_wolfe(
    f, grad, x0::AbstractVector{<:Real};
    tol::Real=1e-6,
    maxiter::Integer=1000,
    alpha0::Real=1.0,
    alpha_max::Real=64.0,
    growth::Real=2.0,
    c1::Real=1e-4,
    c2::Real=0.9,
    max_bracket::Integer=20,
    max_zoom::Integer=50,
    store_history::Bool=true,
)
    check_wolfe_parameters(alpha0, alpha_max, growth, c1, c2, max_bracket, max_zoom)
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
    points = Vector{Float64}[]
    values = Float64[]
    gradient_norms = Float64[]
    steps = Float64[]
    curvatures = Float64[]

    for k in 0:maxiter
        fx isa Real || throw(ArgumentError("f(x) must return a real number."))
        g isa AbstractVector{<:Real} || throw(ArgumentError("grad(x) must return a real vector."))
        length(g) == length(x) || throw(DimensionMismatch("grad(x) and x must have the same length."))
        gnorm = norm(g)
        isfinite(fx) && all(isfinite,g) && isfinite(gnorm) || error("Nonfinite objective or gradient at iteration $k.")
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

        search = strong_wolfe(f, grad, x, -g; fx, g, alpha0, alpha_max,
                              growth, c1, c2, max_bracket, max_zoom)
        f_calls += search.f_calls
        g_calls += search.g_calls
        if search.status != :accepted
            status = search.status
            break
        end
        if store_history
            s = search.x - x
            y = search.gradient - g
            push!(steps, search.alpha)
            push!(curvatures, dot(s,y))
        end
        x = search.x
        fx = search.value
        g = search.gradient
    end
    return (; x, value=fx, gradient_norm=gnorm, iterations, status,
              f_calls, g_calls, points, values, gradient_norms, steps, curvatures)
end

function run_wolfe_demo()
    problem = quadratic_example()
    x0, g0, fx0 = problem.x0, problem.grad(problem.x0), problem.f(problem.x0)
    println("Strong Wolfe: Armijo decrease AND directional-slope control")
    @printf("Initial slope = %.3f; allowed slope magnitude = %.3f\n", -dot(g0,g0), 0.9*dot(g0,g0))
    println("\nSearch starting at alpha = 1:")
    search = strong_wolfe(problem.f, problem.grad, x0, -g0; fx=fx0, g=g0, store_trials=true)
    @printf("%9s %10s %13s %13s %9s %12s\n", "phase", "alpha", "f(trial)", "slope", "Armijo", "curvature")
    for t in search.trials
        slope_text = t.gradient_evaluated ? @sprintf("%.6f",t.slope) : "not checked"
        curvature_text = t.gradient_evaluated ? string(t.curvature) : "not checked"
        @printf("%9s %10.6f %13.6f %13s %9s %12s\n", string(t.phase), t.alpha,
                t.value, slope_text, string(t.armijo), curvature_text)
    end
    println("Accepted alpha: ", search.alpha)

    # An undersized trial must be enlarged, not repeatedly halved.
    small = strong_wolfe(problem.f, problem.grad, x0, -g0;
                         fx=fx0, g=g0, alpha0=0.001, store_trials=true)
    println("\nStarting at alpha = 0.001, trial sizes are: ", [t.alpha for t in small.trials])
    println("First trial passes Armijo: ", small.trials[1].armijo,
            "; passes strong curvature: ", small.trials[1].curvature)
    println("Accepted alpha after growing the step: ", small.alpha)

    nf, ng = Ref(0), Ref(0)
    counted_f = x -> (nf[] += 1; problem.f(x))
    counted_g = x -> (ng[] += 1; problem.grad(x))
    fixed = gradient_descent(counted_f, counted_g, x0; store_history=false)
    armijo = gradient_descent_armijo(problem.f, problem.grad, x0; store_history=false)
    wolfe = gradient_descent_wolfe(problem.f, problem.grad, x0)
    println("\nSame quadratic and tolerance 1e-6:")
    @printf("%-20s %8s %9s %9s %14s %14s\n", "method", "updates", "f calls", "g calls", "norm(grad)", "status")
    @printf("%-20s %8d %9d %9d %14.6e %14s\n", "Fixed alpha=0.1", fixed.iterations, nf[], ng[], fixed.gradient_norm, string(fixed.status))
    for (name, r) in (("Armijo",armijo),("Strong Wolfe",wolfe))
        @printf("%-20s %8d %9d %9d %14.6e %14s\n", name, r.iterations, r.f_calls, r.g_calls, r.gradient_norm, string(r.status))
    end
    println("All stored s'y values positive: ", all(v -> v > 0, wolfe.curvatures))
    println("Final point: ", wolfe.x)
    println("The extra condition prepares the curvature pairs for BFGS; it does not promise fewer updates.")
    return (; fixed, armijo, wolfe, search, small)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_wolfe_demo()
end
