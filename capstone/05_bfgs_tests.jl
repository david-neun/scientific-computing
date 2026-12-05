using Test
using LinearAlgebra

let source = joinpath(@__DIR__,"05_bfgs_demo.jl")
    isfile(source) || error("Missing file: $source\nKeep all 05 scripts directly inside capstone/.")
    include(source)
end

@testset "Inverse BFGS update" begin
    H0 = Matrix{Float64}(I,2,2)
    s = [-0.25,-1.125]
    y = [-0.25,-10.125]
    u = bfgs_inverse_update(H0,s,y)
    @test u.status == :updated
    @test u.sy == 11.453125
    @test u.H*y ≈ s atol=1e-13
    @test issymmetric(u.H)
    @test isposdef(Symmetric(u.H))
    @test H0 == Matrix{Float64}(I,2,2) && s == [-0.25,-1.125] && y == [-0.25,-10.125]

    # Independent factored formula is a small-matrix test oracle only.
    # The solver uses the expanded O(n^2) update, not this matrix product.
    H = [2.0 0.25; 0.25 1.0]
    A = [4.0 1.0; 1.0 3.0]
    s2 = [1.0,-2.0]; y2 = A*s2; rho = 1/dot(s2,y2)
    V = I-rho*s2*y2'
    expected = V*H*V'+rho*s2*s2'
    u2 = bfgs_inverse_update(H,s2,y2)
    @test u2.H ≈ expected
    @test u2.H*y2 ≈ s2
    @test isposdef(Symmetric(u2.H))
    # The true inverse of a quadratic's Hessian is a fixed point of the update.
    exact_H = A\Matrix{Float64}(I,2,2)
    @test bfgs_inverse_update(exact_H,s2,y2).H ≈ exact_H

    tiny = bfgs_inverse_update(H0,[1e-12,0.0],[2e-12,0.0])
    @test tiny.status == :updated && tiny.H ≈ [0.5 0; 0 1]
    negative = bfgs_inverse_update(H0,[1.0,0.0],[-1.0,0.0])
    @test negative.status == :skipped_curvature && negative.H == H0
    zero_pair = bfgs_inverse_update(H0,zeros(2),zeros(2))
    @test zero_pair.status == :skipped_curvature && zero_pair.H == H0
    unresolved = bfgs_inverse_update(H0,[1.0,0.0],[1e-14,1.0])
    @test unresolved.status == :skipped_curvature && unresolved.H == H0
    huge = bfgs_inverse_update([floatmax(Float64) 0.0; 0.0 floatmax(Float64)],ones(2),ones(2))
    @test huge.status == :skipped_nonfinite && all(isfinite,huge.H)

    @test_throws DimensionMismatch bfgs_inverse_update(H0,[1.0],[2.0])
    @test_throws ArgumentError bfgs_inverse_update([1.0 1.0; 0.0 1.0],s,y)
    @test_throws ArgumentError bfgs_inverse_update(H0,[NaN,0.0],y)
    @test_throws ArgumentError bfgs_inverse_update(H0,s,y;curvature_tol=-1)
    @test_throws ArgumentError bfgs_inverse_update(H0,s,y;curvature_tol=1)
end

@testset "BFGS solver and Wolfe steps" begin
    q = quadratic_example()
    original = copy(q.x0)
    r = bfgs(q.f,q.grad,q.x0)
    @test r.status == :converged && r.gradient_norm <= 1e-6
    @test norm(r.x) <= 1e-6 && r.value <= 1e-12
    @test q.x0 == original
    @test r.points[2] == [1.75,-0.125]
    @test length(r.points) == length(r.values) == length(r.gradient_norms) == r.iterations+1
    @test length(r.steps) == length(r.directions) == length(r.curvatures) == length(r.update_statuses) == r.iterations
    @test all(diff(r.values) .< 0)
    @test all(r.curvatures .> 0)
    @test r.matrix_updates == r.iterations && r.skipped_updates == r.resets == 0
    @test issymmetric(r.inverse_hessian) && isposdef(Symmetric(r.inverse_hessian))
    @test r.directions[1] == -q.grad(q.x0)
    @test !isapprox(r.directions[2],-q.grad(r.points[2]))
    @test all(1:r.iterations) do k
        x,p,a = r.points[k],r.directions[k],r.steps[k]
        xn = r.points[k+1]
        slope = dot(q.grad(x),p)
        xn ≈ x+a*p && slope < 0 &&
        q.f(xn) <= q.f(x)+1e-4*a*slope &&
        abs(dot(q.grad(xn),p)) <= 0.9*abs(slope)
    end
    nf,ng = Ref(0),Ref(0)
    fc = x -> (nf[]+=1; q.f(x))
    gc = x -> (ng[]+=1; q.grad(x))
    counted = bfgs(fc,gc,q.x0)
    @test counted.f_calls == nf[] && counted.g_calls == ng[]
    @test counted.g_calls >= counted.iterations+1
    # A gradient callback may reuse one buffer; previous gradients must survive.
    buffer = zeros(2)
    buffered_g = x -> (buffer .= q.grad(x); buffer)
    buffered = bfgs(q.f,buffered_g,q.x0)
    @test buffered.status == :converged && buffered.x ≈ r.x

    compact = bfgs(q.f,q.grad,q.x0;store_history=false)
    @test compact.x == r.x && compact.inverse_hessian == r.inverse_hessian
    @test compact.f_calls == r.f_calls && compact.g_calls == r.g_calls
    @test all(isempty,(compact.points,compact.values,compact.gradient_norms,compact.steps,compact.directions,compact.curvatures,compact.update_statuses))
    stationary = bfgs(q.f,q.grad,zeros(2);maxiter=0)
    @test stationary.status == :converged && stationary.iterations == 0
    @test stationary.f_calls == stationary.g_calls == 1 && stationary.matrix_updates == 0
    budget = bfgs(q.f,q.grad,q.x0;maxiter=0)
    @test budget.status == :maxiter && budget.x == q.x0 && budget.iterations == 0
    one = bfgs(q.f,q.grad,q.x0;maxiter=1)
    @test one.status == :maxiter && one.iterations == 1 && one.x == [1.75,-0.125]
    fail = bfgs(q.f,q.grad,q.x0;max_zoom=1)
    @test fail.status == :max_zoom && fail.iterations == 0 && fail.x == q.x0
    @test isempty(fail.steps) && fail.matrix_updates == 0
    skip = bfgs(q.f,q.grad,q.x0;curvature_tol=0.999,maxiter=1)
    @test skip.iterations == 1 && skip.skipped_updates == 1 && skip.matrix_updates == 0
    @test skip.x == [1.75,-0.125] && skip.inverse_hessian == Matrix{Float64}(I,2,2)
    easy = bfgs(x -> x[1]^2/2,x -> [x[1]],[2.0])
    @test easy.status == :converged && easy.iterations == 1 && easy.x == [0.0]
    capped = bfgs(x -> -x[1],x -> [-1.0],[0.0];alpha_max=2)
    @test capped.status == :alpha_max && capped.iterations == 0 && capped.x == [0.0]

    @test_throws ArgumentError bfgs(q.f,q.grad,q.x0;tol=0)
    @test_throws ArgumentError bfgs(q.f,q.grad,q.x0;maxiter=-1)
    @test_throws ArgumentError bfgs(q.f,q.grad,q.x0;curvature_tol=1)
    @test_throws ArgumentError bfgs(q.f,q.grad,q.x0;c2=1)
    @test_throws ArgumentError bfgs(q.f,q.grad,Float64[])
    @test_throws ArgumentError bfgs(q.f,q.grad,[NaN,1.0])
    @test_throws ArgumentError bfgs(x -> "bad",q.grad,q.x0)
    @test_throws ArgumentError bfgs(q.f,x -> 2.0,q.x0)
    @test_throws DimensionMismatch bfgs(q.f,x -> [1.0],q.x0)
    @test_throws ErrorException bfgs(x -> Inf,q.grad,q.x0)
    @test_throws ErrorException bfgs(q.f,x -> [Inf,0.0],q.x0)
    @test_throws ErrorException bfgs(x -> error("objective bug"),q.grad,q.x0)
end

@testset "Independent minimizers" begin
    # Coupled SPD quadratic: the minimizer is known from A*x=b.
    n = 8
    A = Matrix(SymTridiagonal(fill(4.0,n),fill(-1.0,n-1)))
    b = collect(1.0:n)
    qf = x -> 0.5*dot(x,A*x)-dot(b,x)
    qg = x -> A*x-b
    r = bfgs(qf,qg,fill(-2.0,n))
    @test r.status == :converged && r.gradient_norm <= 1e-6
    @test r.x ≈ A\b atol=1e-6
    @test isposdef(Symmetric(r.inverse_hessian))

    # Nonlinear, nonconvex benchmark with an independently known minimum.
    rosen = bfgs_rosenbrock_example()
    r2 = bfgs(rosen.f,rosen.grad,rosen.x0)
    @test r2.status == :converged && r2.gradient_norm <= 1e-6
    @test r2.x ≈ ones(2) atol=1e-5
    @test r2.value < 1e-12
    @test all(diff(r2.values) .<= 0)
    @test all(r2.curvatures .> 0)
end
