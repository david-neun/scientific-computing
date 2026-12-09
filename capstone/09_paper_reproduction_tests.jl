using Test
using LinearAlgebra
include(joinpath(@__DIR__,"09_paper_reproduction.jl"))

@testset "Wood definition and analytic gradient" begin
    @test paper_wood(ones(4)) == 0
    @test paper_wood_gradient(ones(4)) == zeros(4)
    @test paper_wood([-3.,-1.,-3.,-1.]) == 19192
    @test paper_wood_gradient([-3.,-1.,-3.,-1.]) == [-12008.,-2080.,-10808.,-1880.]
    for x in ([-3.,-1.,-3.,-1.],[0.3,-0.4,1.2,0.8],[1.1,0.7,-0.5,0.6])
        numerical=zeros(4)
        for j in 1:4
            h=1e-5*max(1,abs(x[j]));p=copy(x);q=copy(x)
            p[j]+=h;q[j]-=h
            numerical[j]=(paper_wood(p)-paper_wood(q))/(2h)
        end
        @test paper_wood_gradient(x) ≈ numerical rtol=2e-8 atol=1e-6
    end
    @test_throws DimensionMismatch paper_wood(zeros(3))
    @test_throws DimensionMismatch paper_wood_gradient(zeros(5))
end

@testset "Published numerical target and measured solves" begin
    @test PAPER_WOOD_COUNTS == Dict(3=>74,4=>67,8=>56)
    @test PAPER_WOOD_BFGS_COUNT == 45
    for method in (:BFGS,:LBFGS_current,:SQN_once), m in (method==:BFGS ? (0,) : (3,4,8))
        case=paper_wood_case(method,m);r=case.result;row=case.row
        @test row.known_minimum_reached
        @test row.callback_counts_match
        @test row.all_steps_strong_wolfe
        @test row.difference_from_paper == row.f_calls-row.paper_f_calls
        @test row.updates == length(r.points)-1
        if method != :BFGS
            @test row.retained_pairs <= m
            @test r.peak_pairs <= m
        end
        if method==:SQN_once
            @test !isempty(r.base_scales)
            @test all(==(r.frozen_gamma),r.base_scales)
            s=r.points[2]-r.points[1]
            y=paper_wood_gradient(r.points[2])-paper_wood_gradient(r.points[1])
            @test r.frozen_gamma ≈ dot(s,y)/dot(y,y)
        end
    end
    r=paper_wood_once(paper_wood,paper_wood_gradient;m=3,maxiter=0)
    @test r.status==:maxiter && r.iterations==0
    @test r.f_calls==r.g_calls==1
    @test r.x==[-3.,-1.,-3.,-1.]
    @test_throws ArgumentError paper_wood_case(:LBFGS_current,2)
    @test_throws ArgumentError paper_wood_case(:unknown)
    # Do not assert equality to 1980 counts or force a preferred memory ranking.
end

@testset "Nocedal section 3: exact quadratic steps and CG equivalence" begin
    for n in (4,8,12), m in (1,3,5)
        p=paper_quadratic(n)
        @test issymmetric(p.A)
        @test isposdef(Symmetric(p.A))
        @test eigvals(Symmetric(p.A)) ≈ collect(1.:n) atol=1e-12
        row=paper_quadratic_check(n,m)
        @test row.theorem_check_passed
        @test row.updates <= n
        @test row.relative_gradient <= 1e-12
        @test row.cg_max_relative_iterate_difference <= 1e-11
        @test row.max_normalized_conjugacy <= 1e-10
        @test row.max_retained_secant_residual <= 1e-10
        @test row.retained_pairs <= m
    end
    @test_throws ArgumentError paper_quadratic(1)
end

@testset "Reproducible output without overwriting an existing run" begin
    mktempdir() do d
        dest=joinpath(d,"run")
        out=run_paper_reproduction(;output=dest)
        @test length(out.wood_rows)==7 && length(out.quadratic_rows)==9
        @test length(readlines(joinpath(dest,"wood_comparison.csv")))==8
        @test length(readlines(joinpath(dest,"quadratic_termination.csv")))==10
        @test occursin("Exact historical counts are not reproduced",read(joinpath(dest,"summary.md"),String))
        @test occursin("SHA256 06_lbfgs.jl",read(joinpath(dest,"metadata.txt"),String))
        @test_throws ErrorException run_paper_reproduction(;output=dest)
    end
end
