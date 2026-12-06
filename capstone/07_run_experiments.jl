using LinearAlgebra
using Statistics
using Printf
using Dates
using SHA

for filename in ("04_gradient_descent_wolfe.jl","05_bfgs.jl","06_lbfgs.jl",
                 "07_benchmark_problems.jl","07_plot_results.jl")
    local source=joinpath(@__DIR__,filename)
    isfile(source) || error("Missing file: $source\nKeep the existing solvers and all new 07 scripts directly inside capstone/.")
    include(source)
end

function experiment_settings(;tol=1e-6,maxiter=3000,repeats=2,seed=2026)
    isfinite(tol) && tol>0 || throw(ArgumentError("tol must be finite and positive."))
    maxiter isa Integer && maxiter>=0 || throw(ArgumentError("maxiter must be a nonnegative integer."))
    repeats isa Integer && repeats>=1 || throw(ArgumentError("repeats must be a positive integer."))
    seed isa Integer && seed>=0 || throw(ArgumentError("seed must be a nonnegative integer."))
    return (;tol=Float64(tol),maxiter=Int(maxiter),repeats=Int(repeats),seed=Int(seed),
              alpha0=1.0,alpha_max=1024.0,growth=2.0,c1=1e-4,c2=0.9,
              max_bracket=20,max_zoom=50,curvature_tol=1e-12)
end

function experiment_solve(p,method,c)
    common=(;tol=c.tol,maxiter=c.maxiter,store_history=false,alpha0=c.alpha0,
              alpha_max=c.alpha_max,growth=c.growth,c1=c.c1,c2=c.c2,
              max_bracket=c.max_bracket,max_zoom=c.max_zoom)
    if method.method=="GD_Wolfe"
        return gradient_descent_wolfe(p.f,p.grad,p.x0;common...)
    elseif method.method=="BFGS"
        return bfgs(p.f,p.grad,p.x0;common...,curvature_tol=c.curvature_tol)
    elseif method.method=="LBFGS"
        return lbfgs(p.f,p.grad,p.x0;common...,m=method.m,scaling=:curvature,
                     curvature_tol=c.curvature_tol)
    end
    throw(ArgumentError("Unknown method: $(method.method)"))
end

function experiment_metrics(r,p,method,c)
    # Verification happens OUTSIDE the measured solve and its evaluation counts.
    value=p.f(r.x)
    gnorm=norm(p.grad(r.x))
    point_error=norm(r.x-p.xstar,Inf)
    gap=abs(value-p.fstar)
    verified=r.status==:converged && gnorm<=c.tol && gap<=1e-8 && point_error<=1e-4
    state_bytes=method.method=="BFGS" ? Base.summarysize(r.inverse_hessian) :
                method.method=="LBFGS" ? Base.summarysize(r.memory) : 0
    retained=method.method=="LBFGS" ? r.retained_pairs : 0
    skipped=hasproperty(r,:skipped_updates) ? r.skipped_updates :
            hasproperty(r,:skipped_pairs) ? r.skipped_pairs : 0
    resets=hasproperty(r,:resets) ? r.resets : 0
    return (;status=string(r.status),iterations=r.iterations,f_calls=r.f_calls,g_calls=r.g_calls,
              f_final=value,gradient_norm=gnorm,solution_error_inf=point_error,
              known_minimum_reached=verified,curvature_state_bytes=state_bytes,
              retained_pairs=retained,skipped,resets)
end

function empty_experiment_metrics()
    return (;status="error",iterations=0,f_calls=0,g_calls=0,f_final=NaN,
              gradient_norm=NaN,solution_error_inf=NaN,known_minimum_reached=false,
              curvature_state_bytes=0,retained_pairs=0,skipped=0,resets=0)
end

# Our CSV schema contains only numeric fields and fixed identifiers. Error
# messages and paths are kept separately, so these files need no CSV package.
function experiment_csv_row(io,row;header=false)
    fields=string.(header ? keys(row) : values(row))
    any(s->any(ch->ch in (',','"','\n','\r'),s),fields) &&
        error("Unexpected delimiter in experiment CSV field.")
    println(io,join(fields,",")); flush(io)
end

function experiment_base(p,method,c,case_id)
    return (;case_id,problem=p.problem,n=p.n,kappa=p.kappa,seed=p.seed,
              method=method.method,m=method.m,tol=c.tol,maxiter=c.maxiter,
              alpha_max=c.alpha_max,repeats=c.repeats,initial_gradient_norm=norm(p.grad(p.x0)))
end

function experiment_summary(base,metrics,samples)
    same=all(s->s.status==metrics.status && s.iterations==metrics.iterations &&
                s.f_calls==metrics.f_calls && s.g_calls==metrics.g_calls &&
                isapprox(s.gradient_norm,metrics.gradient_norm;rtol=1e-10,atol=1e-14),samples)
    return merge(base,metrics,(;
        median_seconds=median([s.seconds for s in samples]),
        min_seconds=minimum(s.seconds for s in samples),
        max_seconds=maximum(s.seconds for s in samples),
        median_allocated_bytes=median([s.allocated_bytes for s in samples]),
        max_compile_seconds=maximum(s.compile_seconds for s in samples),
        repeat_consistent=same))
end

function benchmark_case(p,method,c;case_id=1,raw_io=nothing)
    # Warm up the SAME complete solve. Do not retain its dense matrix during
    # measurements. Compilation/problem setup/output/verification are excluded.
    experiment_solve(p,method,c)
    base=experiment_base(p,method,c,case_id)
    samples=NamedTuple[]
    for rep in 1:c.repeats
        GC.gc()
        timed=@timed experiment_solve(p,method,c)
        metrics=experiment_metrics(timed.value,p,method,c)
        sample=merge(metrics,(;seconds=timed.time,allocated_bytes=timed.bytes,
                               gc_seconds=timed.gctime,
                               compile_seconds=hasproperty(timed,:compile_time) ? timed.compile_time : 0.0))
        push!(samples,sample)
        raw_io===nothing || experiment_csv_row(raw_io,merge(base,(;repeat=rep),sample))
        timed=nothing # Release result arrays before the next repetition.
    end
    return experiment_summary(base,samples[1][keys(empty_experiment_metrics())],samples)
end

function write_experiment_metadata(path,profile,c,total)
    open(path,"w") do io
        println(io,"Capstone experiment suite 07")
        println(io,"Started UTC: ",now(UTC))
        println(io,"Julia: ",VERSION,"; machine: ",Sys.MACHINE,"; CPU: ",Sys.CPU_NAME)
        println(io,"Julia threads: ",Threads.nthreads(),"; BLAS threads: ",BLAS.get_num_threads())
        println(io,"BLAS: ",BLAS.get_config())
        println(io,"Profile: ",profile,"; planned problem/method cases: ",total)
        println(io,"Settings: ",c)
        println(io,"L-BFGS scaling=:curvature; store_history=false for every solver.")
        println(io,"One full unmeasured warm-up per case; GC before each measured repetition.")
        println(io,"Times include GC during solve; exclude setup, verification and output.")
        println(io,"Verification f/g evaluations are outside reported solver call counts.")
        println(io,"curvature_state_bytes = summarysize(H) or summarysize(L-BFGS history); GD=0.")
        println(io,"allocated_bytes = cumulative allocated bytes during a solve, NOT peak memory.")
        println(io,"No peak-process-memory measurement is made.")
        println(io,"Known minimum check: gradient <= tol, objective gap <= 1e-8, point error Inf <= 1e-4.")
        println(io,"Quadratics use a matrix-free Householder rotation; lambda_min=1, lambda_max=kappa.")
        println(io,"Rosenbrock is the CHAINED sum over i=1:n-1; kappa is unspecified (NaN).")
        println(io,"\nSource SHA-256 hashes:")
        for name in ("02_gradient_descent.jl","03_line_search.jl","03_gradient_descent_linesearch.jl",
                     "04_wolfe_line_search.jl","04_gradient_descent_wolfe.jl","05_bfgs.jl",
                     "06_lbfgs.jl","07_benchmark_problems.jl","07_run_experiments.jl","07_plot_results.jl")
            println(io,name," ",bytes2hex(sha256(read(joinpath(@__DIR__,name)))))
        end
    end
end

function run_experiments(;profile=:quick,config=nothing,output=nothing)
    grid=experiment_grid(profile)
    c=config===nothing ? experiment_settings(maxiter=profile==:quick ? 3000 : 20000,
                                            repeats=profile==:quick ? 2 : 3) : config
    BLAS.set_num_threads(1)
    folder=output===nothing ? joinpath(@__DIR__,"results","07",string(profile)*"_"*Dates.format(now(UTC),"yyyymmdd_HHMMSS")) : abspath(expanduser(output))
    ispath(folder) && (!isdir(folder) || !isempty(readdir(folder))) &&
        error("Output already exists and is not empty: $folder\nChoose a fresh output directory; existing results are preserved.")
    mkpath(folder)
    total=length(grid.specs)*length(grid.methods)
    write_experiment_metadata(joinpath(folder,"metadata.txt"),profile,c,total)
    results=NamedTuple[]
    println("Profile: ",profile,"; cases: ",total,"; measured repetitions: ",c.repeats)
    println("Saving each completed case to: ",folder)
    println("All solvers use tol=",c.tol,", maxiter=",c.maxiter,", alpha_max=",c.alpha_max)
    open(joinpath(folder,"summary.csv"),"w") do summary_io
      open(joinpath(folder,"raw_runs.csv"),"w") do raw_io
       open(joinpath(folder,"errors.txt"),"w") do errors_io
        counter=0
        for spec in grid.specs
            p=spec.problem=="quadratic" ? benchmark_quadratic(spec.n,spec.kappa;seed=c.seed) : benchmark_rosenbrock(spec.n;seed=c.seed)
            for method in grid.methods
                counter+=1
                base=experiment_base(p,method,c,counter)
                if counter==1
                    raw_template=merge(base,(;repeat=1),empty_experiment_metrics(),
                                       (;seconds=NaN,allocated_bytes=0,gc_seconds=NaN,compile_seconds=NaN))
                    summary_template=merge(base,empty_experiment_metrics(),
                        (;median_seconds=NaN,min_seconds=NaN,max_seconds=NaN,median_allocated_bytes=NaN,max_compile_seconds=NaN,repeat_consistent=false))
                    experiment_csv_row(raw_io,raw_template;header=true)
                    experiment_csv_row(summary_io,summary_template;header=true)
                end
                row=try
                    benchmark_case(p,method,c;case_id=counter,raw_io)
                catch err
                    err isa InterruptException && rethrow()
                    println(errors_io,"Case ",counter,": ",spec," ",method)
                    showerror(errors_io,err,catch_backtrace()); println(errors_io); flush(errors_io)
                    @warn "Case $counter failed; see errors.txt" exception=err
                    merge(base,empty_experiment_metrics(),
                        (;median_seconds=NaN,min_seconds=NaN,max_seconds=NaN,median_allocated_bytes=NaN,max_compile_seconds=NaN,repeat_consistent=false))
                end
                push!(results,row); experiment_csv_row(summary_io,row)
                @printf("%3d/%3d %-19s n=%4d kappa=%7g %-8s m=%2d updates=%6d %-11s verified=%s\n",
                        counter,total,p.problem,p.n,p.kappa,method.method,method.m,
                        row.iterations,row.status,string(row.known_minimum_reached))
            end
        end
       end
      end
    end
    plots=plot_experiment_results(joinpath(folder,"summary.csv"))
    ok=count(r->r.known_minimum_reached,results)
    errs=count(r->r.status=="error",results)
    println("\nCompleted ",total," cases; known minimum verified: ",ok,"; other outcomes: ",total-ok,"; errors: ",errs)
    println("CSV and metadata: ",folder)
    println("SVG plots: ",length(plots)," files in ",joinpath(folder,"plots"))
    println("Nonconvergence is recorded explicitly. Inspect statuses before comparing timings.")
    return (;folder,results,plots)
end

function experiments_main(args=ARGS)
    if "--help" in args
        println("Usage: julia 07_run_experiments.jl [--quick|--full] [--repeats=N] [--maxiter=N] [--seed=N] [--output=PATH]")
        println("Default: quick profile, 40 cases, 2 measured repeats, 3000 updates. Full: 105 cases, 3 repeats, 20000 updates.")
        return nothing
    end
    "--quick" in args && "--full" in args && throw(ArgumentError("Choose one profile."))
    profile="--full" in args ? :full : :quick
    repeats=profile==:quick ? 2 : 3
    maxiter=profile==:quick ? 3000 : 20000
    seed=2026
    output=nothing
    for arg in args
        arg in ("--quick","--full") && continue
        if startswith(arg,"--repeats=")
            repeats=parse(Int,split(arg,"=";limit=2)[2])
        elseif startswith(arg,"--maxiter=")
            maxiter=parse(Int,split(arg,"=";limit=2)[2])
        elseif startswith(arg,"--seed=")
            seed=parse(Int,split(arg,"=";limit=2)[2])
        elseif startswith(arg,"--output=")
            output=split(arg,"=";limit=2)[2]
            isempty(output) && throw(ArgumentError("output must not be empty."))
        else
            throw(ArgumentError("Unknown option: $arg. Use --help."))
        end
    end
    c=experiment_settings(;repeats,maxiter,seed)
    return run_experiments(;profile,config=c,output)
end

if abspath(PROGRAM_FILE)==@__FILE__
    experiments_main()
end
