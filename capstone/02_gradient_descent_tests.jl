using Test
using LinearAlgebra

solver_file = joinpath(@__DIR__, "02_gradient_descent.jl")
isfile(solver_file) || error("Missing solver: $solver_file\nSave this test beside 02_gradient_descent.jl.")
include(solver_file)

@testset "Fixed-step gradient descent" begin
    problem = quadratic_example()
    original = copy(problem.x0)
    result = gradient_descent(problem.f, problem.grad, problem.x0)

    # Independent solution: x1(k)=2*(1-alpha)^k, x2(k)=(1-9*alpha)^k.
    @test result.status == :converged
    @test result.gradient_norm <= 1e-6
    @test result.gradient_norms[end - 1] > 1e-6
    @test result.iterations == ceil(Int, log(1e-6 / 2) / log(0.9))
    @test result.points[2] ≈ [1.8, 0.1]
    @test result.values[2] ≈ 1.665
    @test all(diff(result.values) .< 0)
    @test all(k -> isapprox(result.points[k + 1],
                           [2 * 0.9^k, 0.1^k]; rtol=2e-12), 0:result.iterations)
    @test problem.x0 == original
    @test length(result.points) == length(result.values) == length(result.gradient_norms) == result.iterations + 1

    # Independently check the supplied analytical gradient by central differences.
    x = [1.3, -0.7]
    h = 1e-6
    directions = ([1.0, 0.0], [0.0, 1.0])
    numerical_gradient = [(problem.f(x + h * e) - problem.f(x - h * e)) / (2h)
                          for e in directions]
    @test numerical_gradient ≈ problem.grad(x) rtol=1e-8

    # Starting at a minimum requires zero updates.
    at_minimum = gradient_descent(problem.f, problem.grad, zeros(2); maxiter=0)
    @test at_minimum.status == :converged
    @test at_minimum.iterations == 0
    @test length(at_minimum.points) == 1

    # Exhausting the iteration budget must not be reported as convergence.
    limited = gradient_descent(problem.f, problem.grad, problem.x0; maxiter=2)
    @test limited.status == :maxiter
    @test limited.iterations == 2
    @test limited.x ≈ [1.62, 0.01]
    no_updates = gradient_descent(problem.f, problem.grad, problem.x0; maxiter=0)
    @test no_updates.status == :maxiter
    @test no_updates.x == problem.x0

    # alpha=0.20 converges while alternating across the steep coordinate.
    alternating = gradient_descent(problem.f, problem.grad, problem.x0; alpha=0.20)
    @test alternating.status == :converged
    @test alternating.points[2][2] < 0 < alternating.points[3][2]

    # alpha=0.25 is unstable here. A rising objective is a valid experiment.
    unstable = gradient_descent(problem.f, problem.grad, problem.x0; alpha=0.25, maxiter=10)
    @test unstable.status == :maxiter
    @test unstable.values[end] > unstable.values[1]

    # A gradient norm above tolerance plus no movement is stagnation, not success.
    stalled = gradient_descent(problem.f, problem.grad, problem.x0; alpha=eps(Float64) / 100)
    @test stalled.status == :stalled
    @test stalled.iterations == 0

    # Memory experiments can disable history without changing the result.
    compact = gradient_descent(problem.f, problem.grad, problem.x0; store_history=false)
    @test compact.x == result.x
    @test compact.iterations == result.iterations
    @test isempty(compact.points) && isempty(compact.values) && isempty(compact.gradient_norms)

    @test_throws ArgumentError gradient_descent(problem.f, problem.grad, problem.x0; alpha=0)
    @test_throws ArgumentError gradient_descent(problem.f, problem.grad, problem.x0; alpha=Inf)
    @test_throws ArgumentError gradient_descent(problem.f, problem.grad, problem.x0; tol=-1)
    @test_throws ArgumentError gradient_descent(problem.f, problem.grad, problem.x0; maxiter=-1)
    @test_throws ArgumentError gradient_descent(problem.f, problem.grad, [NaN, 0.0])
    @test_throws ArgumentError gradient_descent(problem.f, problem.grad, Float64[])
    @test_throws DimensionMismatch gradient_descent(problem.f, x -> [1.0], problem.x0)
    @test_throws ErrorException gradient_descent(x -> Inf, problem.grad, problem.x0)
    @test_throws ErrorException gradient_descent(problem.f, x -> [NaN, 0.0], problem.x0)
end
