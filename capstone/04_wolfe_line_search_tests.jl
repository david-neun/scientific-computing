using Test
using LinearAlgebra

source_file = joinpath(@__DIR__, "04_gradient_descent_wolfe.jl")
isfile(source_file) || error("Missing file: $source_file\nKeep all 04 scripts directly inside capstone/.")
include(source_file)

# Check the defining inequalities directly, independently of the search's flags.
function satisfies_strong_wolfe(r, f, grad, x, p; c1=1e-4, c2=0.9)
    r.status == :accepted || return false
    slope0 = dot(grad(x),p)
    return f(x + r.alpha*p) <= f(x) + c1*r.alpha*slope0 &&
           abs(dot(grad(x + r.alpha*p),p)) <= c2*abs(slope0)
end

@testset "Strong Wolfe search" begin
    problem = quadratic_example()
    x, g = problem.x0, problem.grad(problem.x0)
    p, fx = -g, problem.f(x)
    search = strong_wolfe(problem.f, problem.grad, x, p; fx, g, store_trials=true)
    @test satisfies_strong_wolfe(search, problem.f, problem.grad, x, p)
    @test search.alpha == 0.125
    @test search.x == [1.75, -0.125]
    @test search.value == 1.6015625
    @test search.gradient == [1.75, -1.125]
    @test search.slope == 6.625
    # Independent derivative of 6.5 - 85*a + 366.5*a^2 gives this interval.
    @test (1-0.9)*85/733 <= search.alpha <= (1+0.9)*85/733
    @test search.f_calls == 4 && search.g_calls == 1
    @test search.bracket_iterations == 1 && search.zoom_iterations == 3
    @test [t.phase for t in search.trials] == [:bracket, :zoom, :zoom, :zoom]
    @test all(t -> !t.gradient_evaluated, search.trials[1:3])
    @test x == [2,1] && g == [2,9] && p == [-2,-9]

    # Armijo alone accepts this tiny trial; strong curvature requires expansion.
    small = strong_wolfe(problem.f, problem.grad, x, p; fx, g, alpha0=0.001, store_trials=true)
    @test small.trials[1].armijo && !small.trials[1].curvature
    @test [t.alpha for t in small.trials] == [0.001,0.002,0.004,0.008,0.016]
    @test small.alpha == 0.016
    @test satisfies_strong_wolfe(small, problem.f, problem.grad, x, p)

    # A flatter quadratic needs alpha > 1; pure backtracking cannot find it.
    flat_f(v) = 0.005*v[1]^2
    flat_g(v) = [0.01*v[1]]
    flat = strong_wolfe(flat_f, flat_g, [1.0], [-0.01]; fx=0.005, g=[0.01])
    @test flat.alpha == 16.0
    @test satisfies_strong_wolfe(flat, flat_f, flat_g, [1.0], [-0.01])

    f1(v) = 0.5*v[1]^2
    g1(v) = [v[1]]
    # Armijo passes, derivative is positive: zoom receives reversed endpoints.
    reversed = strong_wolfe(f1,g1,[1.0],[-1.0]; fx=0.5,g=[1.0],alpha0=1.8,c2=0.1,store_trials=true)
    @test reversed.trials[1].armijo && reversed.trials[1].slope > 0
    @test reversed.alpha ≈ 0.9
    @test reversed.zoom_iterations >= 1
    @test satisfies_strong_wolfe(reversed,f1,g1,[1.0],[-1.0]; c2=0.1)

    # During expansion the new objective rises relative to the previous trial.
    rising = strong_wolfe(f1,g1,[1.0],[-1.0]; fx=0.5,g=[1.0],alpha0=0.75,c2=0.1,store_trials=true)
    @test rising.trials[2].value > rising.trials[1].value
    @test rising.zoom_iterations > 0
    @test satisfies_strong_wolfe(rising,f1,g1,[1.0],[-1.0]; c2=0.1)

    # Nonfinite values and derivatives must not be accepted.
    bounded_f(v) = abs(v[1]) < 2 ? f1(v) : Inf
    recovered_f = strong_wolfe(bounded_f,g1,[1.0],[-1.0]; fx=0.5,g=[1.0],alpha0=4.0,store_trials=true)
    @test isinf(recovered_f.trials[1].value)
    @test satisfies_strong_wolfe(recovered_f,bounded_f,g1,[1.0],[-1.0])
    partial_g(v) = v[1] < 0 ? [NaN] : g1(v)
    recovered_g = strong_wolfe(f1,partial_g,[1.0],[-1.0]; fx=0.5,g=[1.0],alpha0=1.5)
    @test recovered_g.alpha == 0.75
    @test satisfies_strong_wolfe(recovered_g,f1,partial_g,[1.0],[-1.0])

    # Nonquadratic validation on the Rosenbrock objective.
    rosen_f(v) = (1-v[1])^2 + 100*(v[2]-v[1]^2)^2
    rosen_g(v) = [-2*(1-v[1])-400*v[1]*(v[2]-v[1]^2), 200*(v[2]-v[1]^2)]
    xr = [-1.2,1.0]
    gr = rosen_g(xr)
    rosen = strong_wolfe(rosen_f,rosen_g,xr,-gr; fx=rosen_f(xr),g=gr)
    @test satisfies_strong_wolfe(rosen,rosen_f,rosen_g,xr,-gr)
    @test dot(rosen.x-xr, rosen.gradient-gr) > 0

    # Independently count actual callback invocations.
    nf, ng = Ref(0), Ref(0)
    counted_f = v -> (nf[] += 1; problem.f(v))
    counted_g = v -> (ng[] += 1; problem.grad(v))
    counted = strong_wolfe(counted_f,counted_g,x,p; fx,g)
    @test counted.f_calls == nf[] && counted.g_calls == ng[]

    bracket_limit = strong_wolfe(problem.f,problem.grad,x,p; fx,g,alpha0=0.001,max_bracket=1)
    @test bracket_limit.status == :max_bracket
    @test bracket_limit.alpha == 0 && bracket_limit.x == x && bracket_limit.gradient == g
    zoom_limit = strong_wolfe(problem.f,problem.grad,x,p; fx,g,max_zoom=1)
    @test zoom_limit.status == :max_zoom && zoom_limit.zoom_iterations == 1
    @test zoom_limit.alpha == 0 && zoom_limit.value == fx

    # The linear objective has no step satisfying curvature: stop at the cap.
    capped = strong_wolfe(v -> -v[1], v -> [-1.0], [0.0], [1.0]; fx=0.0,g=[-1.0],alpha_max=2.0)
    @test capped.status == :alpha_max
    @test capped.alpha == 0 && capped.x == [0.0]
    stalled = strong_wolfe(problem.f,problem.grad,x,p; fx,g,alpha0=eps(Float64)/100)
    @test stalled.status == :stalled && stalled.f_calls == stalled.g_calls == 0

    # A deliberately discontinuous example exercises midpoint-rounding failure.
    jump_f(v) = v[1] < 0.5 ? 1-v[1] : 100.0
    narrow = strong_wolfe(jump_f,v -> [-1.0],[0.0],[1.0]; fx=1.0,g=[-1.0],max_zoom=200)
    @test narrow.status == :interval_too_small
    @test narrow.alpha == 0 && narrow.x == [0.0]

    for bad in ((alpha0=0.0,), (alpha_max=0.5,), (growth=1.0,), (c2=1.0,),
                (c1=0.95,), (max_bracket=0,), (max_zoom=0,))
        @test_throws ArgumentError strong_wolfe(problem.f,problem.grad,x,p; fx,g,bad...)
    end
    @test_throws ArgumentError strong_wolfe(problem.f,problem.grad,x,g; fx,g)
    @test_throws ArgumentError strong_wolfe(problem.f,problem.grad,x,zeros(2); fx,g)
    @test_throws ArgumentError strong_wolfe(problem.f,problem.grad,x,p; fx=NaN,g)
    @test_throws DimensionMismatch strong_wolfe(problem.f,problem.grad,x,[1.0]; fx,g)
    @test_throws DimensionMismatch strong_wolfe(f1,v -> [1.0,2.0],[1.0],[-1.0]; fx=0.5,g=[1.0])
    @test_throws ErrorException strong_wolfe(v -> error("objective bug"),problem.grad,x,p; fx,g)
end

@testset "Gradient descent with strong Wolfe" begin
    problem = quadratic_example()
    result = gradient_descent_wolfe(problem.f,problem.grad,problem.x0)
    @test result.status == :converged && result.gradient_norm <= 1e-6
    @test norm(result.x) <= 1e-6
    @test result.points[2] == [1.75,-0.125]
    @test length(result.points) == result.iterations + 1
    @test length(result.steps) == length(result.curvatures) == result.iterations
    @test all(diff(result.values) .< 0)
    @test all(v -> v > 0, result.curvatures)
    @test all(1:result.iterations) do k
        x = result.points[k]
        g = problem.grad(x)
        p = -g
        next_x = result.points[k+1]
        problem.f(next_x) <= problem.f(x) + 1e-4*result.steps[k]*dot(g,p) &&
        abs(dot(problem.grad(next_x),p)) <= 0.9*abs(dot(g,p))
    end

    nf, ng = Ref(0), Ref(0)
    counted_f = x -> (nf[] += 1; problem.f(x))
    counted_g = x -> (ng[] += 1; problem.grad(x))
    counted = gradient_descent_wolfe(counted_f,counted_g,problem.x0)
    @test counted.f_calls == nf[] && counted.g_calls == ng[]
    stationary = gradient_descent_wolfe(problem.f,problem.grad,zeros(2); maxiter=0)
    @test stationary.status == :converged && stationary.iterations == 0
    @test stationary.f_calls == stationary.g_calls == 1
    no_steps = gradient_descent_wolfe(problem.f,problem.grad,problem.x0; maxiter=0)
    @test no_steps.status == :maxiter && no_steps.x == problem.x0
    limited = gradient_descent_wolfe(problem.f,problem.grad,problem.x0; maxiter=1)
    @test limited.status == :maxiter && limited.iterations == 1
    failed = gradient_descent_wolfe(problem.f,problem.grad,problem.x0; max_zoom=1)
    @test failed.status == :max_zoom && failed.iterations == 0 && failed.x == problem.x0
    compact = gradient_descent_wolfe(problem.f,problem.grad,problem.x0; store_history=false)
    @test compact.x == result.x && compact.f_calls == result.f_calls && compact.g_calls == result.g_calls
    @test isempty(compact.points) && isempty(compact.steps) && isempty(compact.curvatures)

    B, b = [3.0 1.0; 1.0 2.0], [1.0,-2.0]
    coupled = gradient_descent_wolfe(x -> 0.5*dot(x,B*x)-dot(b,x), x -> B*x-b, [-3.0,4.0])
    @test coupled.status == :converged
    @test coupled.x ≈ B\b atol=2e-6
    @test all(v -> v > 0, coupled.curvatures)
    @test_throws ArgumentError gradient_descent_wolfe(problem.f,problem.grad,zeros(2); c2=1.0)
    @test_throws ArgumentError gradient_descent_wolfe(problem.f,problem.grad,problem.x0; tol=0.0)
    @test_throws DimensionMismatch gradient_descent_wolfe(problem.f,x -> [1.0],problem.x0)
end
