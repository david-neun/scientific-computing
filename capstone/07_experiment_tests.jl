using Test
using LinearAlgebra

include(joinpath(@__DIR__,"07_run_experiments.jl"))

@testset "Controlled quadratic" begin
    p=benchmark_quadratic(5,100;seed=7)
    Q=Matrix{Float64}(I,5,5)-2*p.reflector*p.reflector'
    A=Q*Diagonal(p.lambda)*Q'
    @test Q'*Q ≈ Matrix{Float64}(I,5,5)
    @test isposdef(Symmetric(A))
    eig=eigvals(Symmetric(A))
    @test maximum(eig)/minimum(eig) ≈ 100 rtol=1e-12
    @test norm(p.x0) ≈ 1
    @test Q'*p.x0 ≈ fill(1/sqrt(5),5)
    x=[0.2,-0.4,0.3,1.1,-0.1]
    @test p.f(x) ≈ 0.5*dot(x,A*x)
    @test p.grad(x) ≈ A*x
    @test p.f(p.xstar)==0 && p.grad(p.xstar)==zeros(5)
    same=benchmark_quadratic(5,100;seed=7)
    different_kappa=benchmark_quadratic(5,10;seed=7)
    @test same.x0==p.x0 && same.reflector==p.reflector
    @test different_kappa.reflector==p.reflector && different_kappa.x0==p.x0
    @test benchmark_quadratic(5,100;seed=8).reflector!=p.reflector
    @test_throws ArgumentError benchmark_quadratic(1,10)
    @test_throws ArgumentError benchmark_quadratic(5,0.5)
    @test_throws ArgumentError benchmark_quadratic(5,Inf)
    @test_throws ArgumentError benchmark_quadratic(5,10;seed=-1)
end

@testset "Chained Rosenbrock gradient" begin
    p=benchmark_rosenbrock(6)
    @test p.f(ones(6))==0 && p.grad(ones(6))==zeros(6)
    @test p.x0==[-1.2,1,-1.2,1,-1.2,1]
    x=[-0.4,0.3,0.7,-0.2,1.1,0.6]
    finite_difference=zeros(6)
    for i in 1:6
        step=zeros(6); step[i]=1e-6
        finite_difference[i]=(p.f(x+step)-p.f(x-step))/(2e-6)
    end
    @test p.grad(x) ≈ finite_difference rtol=1e-8 atol=1e-6
    p2=benchmark_rosenbrock(2)
    @test p2.f([-1.2,1.0]) ≈ 24.2
    @test p2.grad([-1.2,1.0]) ≈ [-215.6,-88.0]
    @test isnan(p.kappa)
    @test_throws ArgumentError benchmark_rosenbrock(1)
end

@testset "Grid and measurement semantics" begin
    quick,full=experiment_grid(:quick),experiment_grid(:full)
    @test length(quick.specs)*length(quick.methods)==40
    @test length(full.specs)*length(full.methods)==105
    @test [m.m for m in full.methods if m.method=="LBFGS"]==[1,3,5,10,20]
    @test length(unique(quick.specs))==length(quick.specs)
    @test_throws ArgumentError experiment_grid(:bad)
    @test_throws ArgumentError experiment_settings(repeats=0)
    @test_throws ArgumentError experiment_settings(maxiter=-1)
    @test_throws ArgumentError experiment_settings(tol=0)
    @test_throws ArgumentError experiments_main(["--quick","--full"])
    @test_throws ArgumentError experiments_main(["--bad"])
    p=benchmark_quadratic(4,9)
    c=experiment_settings(repeats=2,maxiter=1000)
    for method in ((method="GD_Wolfe",m=0),(method="BFGS",m=0),(method="LBFGS",m=3))
        raw=IOBuffer()
        row=benchmark_case(p,method,c;raw_io=raw)
        @test row.status=="converged" && row.known_minimum_reached
        @test row.gradient_norm<=c.tol && row.solution_error_inf<1e-4
        @test row.min_seconds<=row.median_seconds<=row.max_seconds
        @test row.median_allocated_bytes>=0 && row.repeat_consistent
        @test length(split(chomp(String(take!(raw))),'\n'))==2
        r=experiment_solve(p,method,c)
        @test isempty(r.points) && isempty(r.values)
        if method.method=="GD_Wolfe"
            @test row.curvature_state_bytes==0
        elseif method.method=="BFGS"
            @test row.curvature_state_bytes==Base.summarysize(r.inverse_hessian)
        else
            @test row.curvature_state_bytes==Base.summarysize(r.memory) && row.retained_pairs<=3
        end
    end
    zero_budget=benchmark_case(p,(method="BFGS",m=0),experiment_settings(maxiter=0,repeats=1))
    @test zero_budget.status=="maxiter" && !zero_budget.known_minimum_reached
    @test zero_budget.iterations==0 && zero_budget.f_calls==zero_budget.g_calls==1
    @test_throws ArgumentError experiment_solve(p,(method="unknown",m=0),c)
end

@testset "CSV and plots" begin
    mktempdir() do dir
        p=benchmark_quadratic(4,9)
        row=benchmark_case(p,(method="BFGS",m=0),experiment_settings(repeats=1))
        file=joinpath(dir,"summary.csv")
        open(file,"w") do io
            experiment_csv_row(io,row;header=true)
            experiment_csv_row(io,row)
        end
        parsed=read_experiment_csv(file)
        @test length(parsed)==1 && parsed[1]["method"]=="BFGS"
        @test experiment_number(parsed[1],"iterations")==row.iterations
        svg=joinpath(dir,"test.svg")
        experiment_svg(svg,parsed;xkey="kappa",ykey="iterations",title="Test <plot>",xlabel="kappa",ylabel="updates")
        text=read(svg,String)
        @test occursin("<svg",text) && endswith(strip(text),"</svg>")
        @test occursin("Test &lt;plot&gt;",text) && !occursin("NaN",text)
        parsed[1]["known_minimum_reached"]="false"
        experiment_svg(svg,parsed;xkey="kappa",ykey="iterations",title="Failed",xlabel="kappa",ylabel="updates",success_only=true)
        @test occursin("No eligible values",read(svg,String))
        @test_throws ErrorException experiment_csv_row(IOBuffer(),(bad="comma,value",))
        @test_throws ErrorException run_experiments(output=dir)
    end
end
