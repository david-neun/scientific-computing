using Test
using LinearAlgebra

let source = joinpath(@__DIR__,"06_lbfgs_demo.jl")
    isfile(source) || error("Missing file: $source\nKeep all 06 scripts directly inside capstone/.")
    include(source)
end

# Independent small dense oracle, used ONLY in tests, never by the solver.
# Rebuild from the SAME base scaling and SAME retained pairs as the recursion.
function explicit_lbfgs_matrix(h;scaling=:curvature)
    scale = scaling == :curvature ? h.gamma : 1.0
    H = scale*Matrix{Float64}(I,h.n,h.n)
    for i in 1:length(h)
        s,y,rho = h.s[i],h.y[i],h.rho[i]
        V = I-rho*s*y'
        H = V*H*V'+rho*s*s'
    end
    return H
end

@testset "Bounded curvature history" begin
    h = LBFGSHistory(2,2)
    @test length(h) == 0 && h.gamma == 1
    s,y = [-0.25,-1.125],[-0.25,-10.125]
    r = lbfgs_store_pair!(h,s,y)
    @test r.status == :stored && r.sy == 11.453125
    @test length(h) == 1 && h.rho[1] == 1/r.sy
    @test h.gamma ≈ dot(s,y)/dot(y,y)
    s[1] = 10; y[1] = 20
    @test h.s[1] == [-0.25,-1.125] && h.y[1] == [-0.25,-10.125]
    lbfgs_store_pair!(h,[1.0,0.0],[2.0,0.0])
    old_s,old_y,old_rho = deepcopy(h.s),deepcopy(h.y),copy(h.rho)
    bad = lbfgs_store_pair!(h,[1.0,0.0],[-1.0,0.0])
    @test bad.status == :skipped_curvature
    @test h.s == old_s && h.y == old_y && h.rho == old_rho
    lbfgs_store_pair!(h,[0.0,3.0],[0.0,12.0])
    @test length(h) == 2 && h.s == [[1.0,0.0],[0.0,3.0]]
    @test h.y == [[2.0,0.0],[0.0,12.0]] && h.rho ≈ [0.5,1/36]
    @test h.gamma ≈ 0.25
    # Many insertions leave the same bounded data structure and dimensions.
    for j in 1:100
        lbfgs_store_pair!(h,[Float64(j),1.0],[2.0*j,3.0])
    end
    @test length(h) == h.m && h.s[1][1] == 99 && h.s[2][1] == 100
    @test length(h.s) == length(h.y) == length(h.rho)
    @test all(length(v)==2 for v in vcat(h.s,h.y))
    lbfgs_clear!(h)
    @test isempty(h.s) && isempty(h.y) && isempty(h.rho) && h.gamma == 1
    tiny = lbfgs_store_pair!(h,[1e-12,0.0],[2e-12,0.0])
    @test tiny.status == :stored && h.gamma ≈ 0.5
    zero_pair = lbfgs_store_pair!(h,zeros(2),zeros(2))
    @test zero_pair.status == :skipped_curvature
    unresolved = lbfgs_store_pair!(h,[1.0,0.0],[1e-14,1.0])
    @test unresolved.status == :skipped_curvature && length(h) == 1
    # rho would overflow even though dot(s,y) remains positive and finite.
    overflow = lbfgs_store_pair!(h,[1e-160,0.0],[1e-160,0.0])
    @test overflow.status == :skipped_nonfinite && length(h) == 1
    @test_throws ArgumentError LBFGSHistory(2,0)
    @test_throws ArgumentError LBFGSHistory(0,2)
    @test_throws DimensionMismatch lbfgs_store_pair!(h,[1.0],[1.0])
    @test_throws ArgumentError lbfgs_store_pair!(h,[NaN,0.0],ones(2))
    @test_throws ArgumentError lbfgs_store_pair!(h,ones(2),ones(2);curvature_tol=1)
end

@testset "Two-loop recursion against dense matrices" begin
    h = LBFGSHistory(4,3)
    g = [1.0,-2.0,3.0,0.5]
    @test lbfgs_product(h,g) == g
    @test lbfgs_product(h,g;scaling=:identity) == g
    unchanged = copy(g)
    # Non-collinear pairs with different SPD curvature operators make ordering
    # significant. Each insertion is checked, including after oldest eviction.
    for k in 1:6
        s = [sin(k+i)+0.1*i for i in 1:4]
        A = Matrix(SymTridiagonal(fill(3.0+k,4),fill(-0.4,3)))
        y = A*s
        @test lbfgs_store_pair!(h,s,y).status == :stored
        for scaling in (:identity,:curvature)
            H = explicit_lbfgs_matrix(h;scaling)
            product = lbfgs_product(h,g;scaling)
            @test product ≈ H*g rtol=1e-11 atol=1e-13
            @test dot(g,product) > 0
        end
    end
    @test length(h) == 3 && g == unchanged
    # One-pair identity base recovers the previously verified BFGS update.
    h1 = LBFGSHistory(2,1)
    s,y = [-0.25,-1.125],[-0.25,-10.125]
    lbfgs_store_pair!(h1,s,y)
    H1 = bfgs_inverse_update(Matrix{Float64}(I,2,2),s,y).H
    @test lbfgs_product(h1,[1.75,-1.125];scaling=:identity) ≈ H1*[1.75,-1.125]
    @test lbfgs_product(h1,y) ≈ s atol=1e-13
    @test lbfgs_product(h1,y;scaling=:identity) ≈ s atol=1e-13
    @test_throws ArgumentError lbfgs_product(h1,ones(2);scaling=:unknown)
    @test_throws DimensionMismatch lbfgs_product(h1,[1.0])
    @test_throws ArgumentError lbfgs_product(h1,[NaN,0.0])
end

@testset "L-BFGS solver and safeguards" begin
    q = quadratic_example()
    x0 = copy(q.x0)
    r = lbfgs(q.f,q.grad,x0;m=2)
    @test r.status == :converged && r.gradient_norm <= 1e-6
    @test norm(r.x) <= 1e-6 && r.value < 1e-12
    @test x0 == q.x0
    @test r.points[2] == [1.75,-0.125]
    @test r.directions[1] == -q.grad(x0)
    @test length(r.points) == length(r.values) == length(r.gradient_norms) == length(r.retained_counts) == r.iterations+1
    @test length(r.steps) == length(r.directions) == length(r.curvatures) == length(r.pair_statuses) == r.iterations
    @test all(diff(r.values) .< 0) && all(r.curvatures .> 0)
    @test maximum(r.retained_counts) <= r.m && r.peak_pairs <= r.m
    @test r.stored_pairs == r.iterations && r.skipped_pairs == r.resets == 0
    @test r.retained_pairs == min(r.m,r.stored_pairs)
    @test r.memory.s[end] ≈ r.points[end]-r.points[end-1]
    @test !hasproperty(r,:inverse_hessian)
    @test all(1:r.iterations) do k
        x,xn,p,a = r.points[k],r.points[k+1],r.directions[k],r.steps[k]
        slope = dot(q.grad(x),p)
        xn ≈ x+a*p && slope < 0 &&
        q.f(xn) <= q.f(x)+1e-4*a*slope &&
        abs(dot(q.grad(xn),p)) <= 0.9*abs(slope)
    end

    full = bfgs(q.f,q.grad,x0;alpha_max=1024.0)
    untruncated = lbfgs(q.f,q.grad,x0;m=20,scaling=:identity)
    @test untruncated.iterations == full.iterations && untruncated.iterations < 20
    @test all(isapprox(a,b;atol=1e-11,rtol=1e-9) for (a,b) in zip(untruncated.points,full.points))
    @test untruncated.steps == full.steps
    nf,ng = Ref(0),Ref(0)
    fc = x -> (nf[]+=1;q.f(x))
    gc = x -> (ng[]+=1;q.grad(x))
    counted = lbfgs(fc,gc,x0;m=2)
    @test counted.f_calls == nf[] && counted.g_calls == ng[]
    @test counted.g_calls >= counted.iterations+1
    buffer = zeros(2)
    buffered = lbfgs(q.f,x -> (buffer .= q.grad(x);buffer),x0;m=2)
    @test buffered.status == :converged && buffered.x ≈ r.x
    compact = lbfgs(q.f,q.grad,x0;m=2,store_history=false)
    @test compact.x == r.x && compact.f_calls == r.f_calls && compact.g_calls == r.g_calls
    @test compact.retained_pairs <= 2 && compact.memory.s == r.memory.s
    @test all(isempty,(compact.points,compact.values,compact.gradient_norms,compact.steps,compact.directions,compact.curvatures,compact.pair_statuses,compact.retained_counts))

    stationary = lbfgs(q.f,q.grad,zeros(2);maxiter=0)
    @test stationary.status == :converged && stationary.iterations == 0
    @test stationary.f_calls == stationary.g_calls == 1 && stationary.retained_pairs == 0
    budget = lbfgs(q.f,q.grad,x0;maxiter=0)
    @test budget.status == :maxiter && budget.iterations == 0 && budget.x == x0
    one = lbfgs(q.f,q.grad,x0;maxiter=1)
    @test one.status == :maxiter && one.iterations == 1 && one.retained_pairs == 1
    fail = lbfgs(q.f,q.grad,x0;max_zoom=1)
    @test fail.status == :max_zoom && fail.x == x0 && fail.iterations == 0
    @test fail.retained_pairs == 0 && isempty(fail.steps)
    skip = lbfgs(q.f,q.grad,x0;curvature_tol=0.999,maxiter=1)
    @test skip.iterations == 1 && skip.skipped_pairs == 1 && skip.retained_pairs == 0
    @test skip.x == [1.75,-0.125]
    capped = lbfgs(x -> -x[1],x -> [-1.0],[0.0];alpha_max=2)
    @test capped.status == :alpha_max && capped.iterations == 0 && capped.x == [0.0]
    easy = lbfgs(x -> x[1]^2/2,x -> [x[1]],[2.0])
    @test easy.status == :converged && easy.iterations == 1 && easy.x == [0.0]
    @test_throws ArgumentError lbfgs(q.f,q.grad,x0;m=0)
    @test_throws ArgumentError lbfgs(q.f,q.grad,x0;scaling=:bad)
    @test_throws ArgumentError lbfgs(q.f,q.grad,x0;tol=0)
    @test_throws ArgumentError lbfgs(q.f,q.grad,x0;maxiter=-1)
    @test_throws ArgumentError lbfgs(q.f,q.grad,x0;curvature_tol=1)
    @test_throws ArgumentError lbfgs(q.f,q.grad,x0;c2=1)
    @test_throws ArgumentError lbfgs(q.f,q.grad,Float64[])
    @test_throws ArgumentError lbfgs(q.f,q.grad,[NaN,1.0])
    @test_throws ArgumentError lbfgs(x -> "bad",q.grad,x0)
    @test_throws ArgumentError lbfgs(q.f,x -> 2.0,x0)
    @test_throws DimensionMismatch lbfgs(q.f,x -> [1.0],x0)
    @test_throws ErrorException lbfgs(x -> Inf,q.grad,x0)
    @test_throws ErrorException lbfgs(q.f,x -> [Inf,0.0],x0)
    @test_throws ErrorException lbfgs(x -> error("objective bug"),q.grad,x0)
end

@testset "Independent minimizers and memory limit" begin
    # A higher-dimensional diagonal objective does not allocate a dense A.
    n = 100
    d = exp.(range(0,log(50.0);length=n))
    target = cos.(1.0:n)
    f = x -> 0.5*dot(x-target,d.*(x-target))
    grad = x -> d.*(x-target)
    r = lbfgs(f,grad,zeros(n);m=3,maxiter=2000,store_history=false)
    @test r.status == :converged && r.gradient_norm <= 1e-6
    @test norm(r.x-target) <= 1e-6
    @test r.iterations > 3 && r.retained_pairs == r.peak_pairs == 3
    @test length(r.memory.s) == length(r.memory.y) == length(r.memory.rho) == 3
    @test all(length(v)==n for v in vcat(r.memory.s,r.memory.y))
    @test isempty(r.points) && isempty(r.directions)

    rp = bfgs_rosenbrock_example()
    # Regression: a short scaled direction needs a multiplier above 64.
    restricted = lbfgs(rp.f,rp.grad,rp.x0;m=5,alpha_max=64)
    @test restricted.status == :alpha_max && restricted.gradient_norm > 1e-6
    rosen = lbfgs(rp.f,rp.grad,rp.x0;m=5)
    @test rosen.status == :converged && rosen.gradient_norm <= 1e-6
    @test rosen.x ≈ ones(2) atol=1e-5
    @test rosen.value < 1e-12 && all(diff(rosen.values) .<= 0)
    @test rosen.retained_pairs <= 5 && rosen.peak_pairs <= 5
    @test maximum(rosen.steps) > 64
end
