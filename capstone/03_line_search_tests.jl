using Test
using LinearAlgebra

source_file = joinpath(@__DIR__, "03_gradient_descent_linesearch.jl")
isfile(source_file) || error("Missing file: $source_file\nSave all three 03 scripts inside capstone/.")
include(source_file)

@testset "Armijo backtracking" begin
    problem = quadratic_example()
    x = copy(problem.x0)
    g = problem.grad(x)
    p = -g
    fx = problem.f(x)
    search = armijo_backtracking(problem.f, x, p; fx, g, store_trials=true)

    # Independent polynomial: f(x + alpha*p) = 6.5 - 85*alpha + 366.5*alpha^2.
    @test search.status == :accepted
    @test search.alpha == 0.125
    @test search.x == [1.75, -0.125]
    @test search.value == 1.6015625
    @test search.evaluations == 4
    @test search.backtracks == 3
    @test [t.alpha for t in search.trials] == [1, 0.5, 0.25, 0.125]
    @test [t.accepted for t in search.trials] == [false, false, false, true]
    @test all(t -> isapprox(t.value, 6.5 - 85*t.alpha + 366.5*t.alpha^2), search.trials)
    @test all(t -> isapprox(t.bound, 6.5 - 0.0085*t.alpha), search.trials)
    @test x == problem.x0 && g == [2, 9] && p == [-2, -9]

    # The budget counts reductions, not successful optimizer updates.
    failed = armijo_backtracking(problem.f, x, p; fx, g, max_backtracks=0)
    @test failed.status == :max_backtracks
    @test failed.evaluations == 1
    @test failed.alpha == 0 && failed.x == x && failed.value == fx

    # A one-dimensional quadratic accepts its first trial at the exact minimum.
    easy = armijo_backtracking(v -> v[1]^2/2, [1.0], [-1.0]; fx=0.5, g=[1.0], max_backtracks=0)
    @test easy.status == :accepted && easy.alpha == 1
    @test easy.x == [0.0] && easy.value == 0
    @test easy.evaluations == 1 && easy.backtracks == 0

    # A nonfinite trial is rejected, and a shorter finite step can still succeed.
    bounded_f(v) = abs(v[1]) < 2 ? v[1]^2 : Inf
    recovered = armijo_backtracking(bounded_f, [1.0], [-2.0]; fx=1.0, g=[2.0], alpha0=2.0, store_trials=true)
    @test recovered.status == :accepted && recovered.alpha == 0.5
    @test isinf(recovered.trials[1].value)
    @test recovered.evaluations == 3

    stalled = armijo_backtracking(problem.f, x, p; fx, g, alpha0=eps(Float64)/100)
    @test stalled.status == :stalled && stalled.alpha == 0
    @test stalled.evaluations == 0 && stalled.x == x
    @test_throws ArgumentError armijo_backtracking(problem.f, x, g; fx, g)
    @test_throws ArgumentError armijo_backtracking(problem.f, x, p; fx, g, alpha0=0)
    @test_throws ArgumentError armijo_backtracking(problem.f, x, p; fx, g, alpha0=Inf)
    @test_throws ArgumentError armijo_backtracking(problem.f, x, p; fx, g, rho=1)
    @test_throws ArgumentError armijo_backtracking(problem.f, x, p; fx, g, c1=0)
    @test_throws ArgumentError armijo_backtracking(problem.f, x, p; fx, g, max_backtracks=-1)
    @test_throws DimensionMismatch armijo_backtracking(problem.f, x, [1.0]; fx, g)
    @test_throws ArgumentError armijo_backtracking(problem.f, x, p; fx=NaN, g)
    @test_throws ErrorException armijo_backtracking(v -> error("objective bug"), x, p; fx, g)
end

@testset "Gradient descent with Armijo" begin
    problem = quadratic_example()
    result = gradient_descent_armijo(problem.f, problem.grad, problem.x0)
    @test result.status == :converged
    @test result.gradient_norm <= 1e-6
    @test norm(result.x) <= 1e-6
    @test length(result.steps) == result.iterations
    @test length(result.points) == length(result.values) == length(result.gradient_norms) == result.iterations + 1
    @test all(diff(result.values) .< 0)
    @test result.points[2] == [1.75, -0.125]
    @test all(k -> result.values[k+1] <= result.values[k] - 1e-4*result.steps[k]*dot(problem.grad(result.points[k]), problem.grad(result.points[k])), 1:result.iterations)

    # Independently count calls; the algorithm must reuse accepted trial values.
    nf, ng = Ref(0), Ref(0)
    counted_f = x -> (nf[] += 1; problem.f(x))
    counted_g = x -> (ng[] += 1; problem.grad(x))
    counted = gradient_descent_armijo(counted_f, counted_g, problem.x0)
    @test counted.f_calls == nf[]
    @test counted.g_calls == ng[] == counted.iterations + 1

    stationary = gradient_descent_armijo(problem.f, problem.grad, zeros(2); maxiter=0)
    @test stationary.status == :converged && stationary.iterations == 0
    @test stationary.f_calls == stationary.g_calls == 1
    limited = gradient_descent_armijo(problem.f, problem.grad, problem.x0; maxiter=1)
    @test limited.status == :maxiter && limited.iterations == 1
    @test limited.x == [1.75, -0.125]
    failed = gradient_descent_armijo(problem.f, problem.grad, problem.x0; max_backtracks=0)
    @test failed.status == :max_backtracks && failed.iterations == 0
    @test failed.x == problem.x0 && isempty(failed.steps)
    stalled = gradient_descent_armijo(problem.f, problem.grad, problem.x0; alpha0=eps(Float64)/100)
    @test stalled.status == :stalled && stalled.iterations == 0
    compact = gradient_descent_armijo(problem.f, problem.grad, problem.x0; store_history=false)
    @test compact.x == result.x && compact.f_calls == result.f_calls
    @test isempty(compact.points) && isempty(compact.values) && isempty(compact.gradient_norms) && isempty(compact.steps)

    # A coupled quadratic has a known solution from a linear solve.
    B = [3.0 1.0; 1.0 2.0]
    b = [1.0, -2.0]
    coupled = gradient_descent_armijo(x -> 0.5*dot(x, B*x)-dot(b,x), x -> B*x-b, [-3.0, 4.0])
    @test coupled.status == :converged
    @test coupled.x ≈ B\b atol=2e-6

    @test_throws ArgumentError gradient_descent_armijo(problem.f, problem.grad, zeros(2); alpha0=0)
    @test_throws ArgumentError gradient_descent_armijo(problem.f, problem.grad, problem.x0; tol=0)
    @test_throws ArgumentError gradient_descent_armijo(problem.f, problem.grad, problem.x0; maxiter=-1)
    @test_throws ArgumentError gradient_descent_armijo(problem.f, problem.grad, [NaN, 0.0])
    @test_throws DimensionMismatch gradient_descent_armijo(problem.f, x -> [1.0], problem.x0)
end
