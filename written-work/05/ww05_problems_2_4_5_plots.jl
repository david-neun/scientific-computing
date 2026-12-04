# Written Work 5 - Problems 2(b), 4(c,d), 5
# Install once: julia -e 'using Pkg; Pkg.add(["Optim", "Plots"])'
# Run: julia ww05_problems_2_4_5_plots.jl
# No matrix inverses. All iteration counts count updates, not x0.
# Save plots and numerical report beside this script.
ENV["GKSwstype"] = "100"  # GR offscreen rendering; no GUI required
using LinearAlgebra, Printf, Optim, Plots

gr()
const TOL = 1e-6
const LIMIT = 1_000_000
const OUT = joinpath(@__DIR__, "ww05_results")
mkpath(OUT)
const GD_ALPHAS = [0.0005, 0.001, 0.0015, 0.0018, 0.0019, 0.00195,
                   0.00199, 0.002, 0.0021, 0.0025, 0.003]
const ADAM_ALPHAS = [0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05]

function report(io, message)
    println(message)
    println(io, message)
    flush(io)
end
function savefigure(p, name)
    path = joinpath(OUT, name * ".png")
    savefig(p, path)
    println("Saved: ", path)
end
# Avoid log(0) in plots; retain actual residuals in the report.
logsafe(v) = [isfinite(t) ? max(t, 1e-16) : NaN for t in v]
function showresult(io, label, r)
    report(io, @sprintf("%s | updates=%d | residual=%.12e | converged=%s",
                        label, r.iterations, r.residual, string(r.converged)))
    report(io, "  x = [" * join([@sprintf("%.12g", t) for t in r.x], ", ") * "]")
end

# =============================================================
# Problem 2(b): f(x) = A*x + x.^3 + b
# Newton correction: (A + 3*diag(x.^2))*s = -f(x)
# =============================================================
function root_newton(A, b; tol=TOL, maxiter=100)
    x = zeros(length(b))
    history = Float64[]
    path = Vector{Float64}[]
    for k in 0:maxiter
        r = A*x + x.^3 + b
        nr = norm(r, Inf)
        push!(history, nr)
        push!(path, copy(x))
        if nr < tol || k == maxiter || !isfinite(nr)
            return (x=x, iterations=k, residual=nr, converged=nr < tol,
                    history=history, path=path)
        end
        J = A + Diagonal(3 .* x.^2)
        s = J \ (-r)             # solve linear system, not inv(J)
        x = x + s
    end
end
function problem2(io)
    report(io, "\nPROBLEM 2(b): nonlinear systems")
    cases = ([4.0], [-12.0], [-3.0,-1.0], [1.0,2.0],
             [1.0,-2.0,3.0,-4.0,5.0], Float64.(1:10))
    p = plot(title="Problem 2(b): Newton residuals", xlabel="Newton updates",
             ylabel="Infinity norm of residual", yscale=:log10,
             legend=:bottomleft, size=(950,600), dpi=170)
    example = nothing
    for (i,b) in enumerate(cases)
        n = length(b)
        A = SymTridiagonal(fill(2.0,n), ones(n-1))
        @assert isposdef(A)
        r = root_newton(A,b)
        report(io, "Case $i: n=$n, b=$b")
        showresult(io, "Newton", r)
        plot!(p, 0:r.iterations, logsafe(r.history), marker=:circle,
              linewidth=2, label="Case $i (n=$n)")
        if i == 3
            example = r
        end
    end
    hline!(p, [TOL], linestyle=:dash, color=:black, label="Tolerance 1e-6")
    savefigure(p, "02_newton_convergence")

    # For b = [-3,-1], simultaneous zero curves meet at (1,0).
    # f1=0 => x2=3-2*x1-x1^3; f2=0 => x1=1-2*x2-x2^3.
    u = range(-0.2, 1.9; length=500)
    v = range(-0.6, 0.7; length=500)
    p = plot(u, 3 .- 2 .* u .- u.^3, label="f1(x)=0", linewidth=2,
             xlims=(-0.2,1.9), ylims=(-0.6,0.7), xlabel="x1", ylabel="x2",
             title="Problem 2(b): Newton path, n=2", size=(900,600), dpi=170)
    plot!(p, 1 .- 2 .* v .- v.^3, v, linewidth=2, label="f2(x)=0")
    xs = [x[1] for x in example.path]; ys = [x[2] for x in example.path]
    plot!(p, xs, ys, marker=:circle, linewidth=2, label="Newton iterates")
    scatter!(p, [1.0], [0.0], marker=:star5, markersize=9, label="Exact root")
    savefigure(p, "02_newton_path")
end

# =============================================================
# Problems 4 and 5: Rosenbrock, a=1, b=100
# =============================================================
f(x::AbstractVector) = (1-x[1])^2 + 100*(x[2]-x[1]^2)^2
function g!(G::AbstractVector, x::AbstractVector)
    u,v = x
    t = v-u^2
    G[1] = 2*(u-1)-400*u*t
    G[2] = 200*t
    return G
end
g(x) = g!(zeros(2),x)
function H(x)
    u,v = x
    return [2-400*v+1200*u^2  -400*u; -400*u  200.0]
end

# Store full history only for selected runs, not the million-step failures.
function minimize_rosen(; method=:newton, alpha=0.001, tol=TOL,
                         maxiter=LIMIT, record=false)
    x = zeros(2)
    grad = zeros(2)
    history = Float64[]
    values = Float64[]
    path = Vector{Float64}[]
    for k in 0:maxiter
        g!(grad,x)
        nr = norm(grad,Inf)
        if record
            push!(history,nr); push!(values,f(x)); push!(path,copy(x))
        end
        if nr < tol || k == maxiter || !isfinite(nr)
            return (x=x, iterations=k, residual=nr, converged=nr < tol,
                    history=history, values=values, path=path)
        end
        if method == :newton
            x += H(x) \ (-grad)
        elseif method == :gd
            x .-= alpha .* grad
        else
            error("Unknown method: $method")
        end
    end
end

function convergence_plot(runs; title="Rosenbrock convergence", objective=false)
    p = plot(title=title, xlabel="Iteration (updates)",
             ylabel=objective ? "Objective f(x)" : "Infinity norm of gradient",
             yscale=:log10, size=(1000,650), dpi=170, legend=:topright)
    for (label,r) in runs
        y = objective ? r.values : r.history
        isempty(y) && continue
        plot!(p, 0:(length(y)-1), logsafe(y), linewidth=2, label=label)
    end
    if !objective
        hline!(p,[TOL], color=:black, linestyle=:dash, label="Tolerance 1e-6")
    end
    p
end
function rosen_contours(runs; title="Rosenbrock optimization paths")
    u = range(-0.35,1.35;length=300)
    v = range(-0.4,1.55;length=300)
    Z = [log10(1+f([a,b])) for b in v, a in u]
    p = contour(u,v,Z, levels=22, color=:grays, colorbar=false,
                xlabel="x1", ylabel="x2", title=title, size=(900,700), dpi=170,
                xlims=(-0.35,1.35), ylims=(-0.4,1.55), aspect_ratio=:equal,
                legend=:topleft)
    for (label,r) in runs
        isempty(r.path) && continue
        n = length(r.path)
        # Thin long trajectories for plotting only; preserve first and last.
        idx = unique(vcat(collect(1:max(1,cld(n,2000)):n), n))
        xs = [r.path[i][1] for i in idx]; ys = [r.path[i][2] for i in idx]
        plot!(p,xs,ys, linewidth=2, label=label,
              marker=n <= 50 ? :circle : :none, markersize=3)
    end
    scatter!(p,[0.0],[0.0],marker=:circle, color=:black,label="Start")
    scatter!(p,[1.0],[1.0],marker=:star5, markersize=9, color=:green,label="Minimum")
    p
end
function tuning_plot(alphas, results; title)
    ok = findall(r -> r.converged, results)
    fail = findall(r -> !r.converged, results)
    p = plot(title=title, xlabel="Step size alpha", ylabel="Iterations (updates)",
             xscale=:log10, yscale=:log10, size=(950,600), dpi=170)
    if !isempty(ok)
        plot!(p, alphas[ok], [max(results[i].iterations,1) for i in ok],
              marker=:circle, linewidth=2, label="Tolerance satisfied")
    end
    if !isempty(fail)
        scatter!(p, alphas[fail], [max(results[i].iterations,1) for i in fail],
                 marker=:x, markersize=7, color=:red, label="Tolerance not satisfied")
    end
    p
end
function problem4(io)
    report(io,"\nPROBLEM 4(c): Rosenbrock, Newton and gradient descent")
    nr = minimize_rosen(method=:newton,record=true)
    showresult(io,"Newton-Raphson",nr)
    report(io,"Newton trajectory: $(nr.path)")
    results = []
    for alpha in GD_ALPHAS
        r = minimize_rosen(method=:gd,alpha=alpha)
        push!(results,r)
        showresult(io,"GD alpha=$alpha",r)
    end
    ok = findall(r -> r.converged,results)
    isempty(ok) && error("No GD trial met the tolerance")
    bestidx = ok[argmin([results[i].iterations for i in ok])]
    bestalpha = GD_ALPHAS[bestidx]
    gd = minimize_rosen(method=:gd,alpha=bestalpha,record=true)
    showresult(io,"Best tested GD alpha=$bestalpha",gd)
    savefigure(tuning_plot(GD_ALPHAS,results;title="Problem 4(c): GD step-size trials"), "04_gd_tuning")

    report(io,"\nPROBLEM 4(d): theoretical step size")
    lambda = eigen(Symmetric(H([1.0,1.0]))).values
    alpha_star = 2/(minimum(lambda)+maximum(lambda))
    report(io,"Hessian at minimum: $(H([1.0,1.0]))")
    report(io,"Eigenvalues: $lambda")
    report(io,"Condition number: $(maximum(lambda)/minimum(lambda))")
    report(io,@sprintf("Optimal local quadratic alpha = %.15g",alpha_star))
    gdstar = minimize_rosen(method=:gd,alpha=alpha_star,record=true)
    showresult(io,"GD theoretical alpha",gdstar)
    report(io,"Iteration difference (tested - theoretical): $(gd.iterations-gdstar.iterations)")

    runs = [("Newton",nr),("GD tuned",gd),("GD theoretical",gdstar)]
    savefigure(convergence_plot(runs;title="Problem 4: gradient convergence"),"04_gradient_convergence")
    savefigure(rosen_contours(runs;title="Problem 4: Newton and GD paths"),"04_rosenbrock_paths")
    u=range(-1.5,1.5;length=160); v=range(-0.5,2.0;length=160)
    Z=[log10(1+f([a,b])) for b in v, a in u]
    p=surface(u,v,Z, xlabel="x1",ylabel="x2",zlabel="log10(1 + f)",
              title="Rosenbrock surface (log-scaled height)",camera=(45,35),
              color=:viridis, size=(950,700),dpi=170,legend=false)
    scatter!(p,[1.0],[1.0],[0.0],markersize=6,color=:red,label="Minimum")
    savefigure(p,"04_rosenbrock_surface")
    return runs
end

# =============================================================
# Problem 5: actual Optim.jl Adam and BFGS (professor's API)
# =============================================================
function optim_run(method; record=false)
    options = Optim.Options(g_tol=TOL, iterations=LIMIT,
                            store_trace=record, extended_trace=record,
                            show_trace=false)
    result = Optim.optimize(f,g!,zeros(2),method,options)
    x = copy(Optim.minimizer(result))
    nr = norm(g(x),Inf)
    history = Float64[]; values = Float64[]; path = Vector{Float64}[]
    if record
        tr = Optim.trace(result)
        # Trace includes iteration zero; extended trace usually stores x.
        # If a package version lacks x metadata, still plot gradient/objective.
        have_x = all(t -> haskey(t.metadata,"x"), tr)
        for t in tr
            push!(values,Float64(t.value))
            if have_x
                pt = Float64.(t.metadata["x"])
                push!(path,copy(pt))
                push!(history,norm(g(pt),Inf))
            else
                push!(history,Float64(t.g_norm))
            end
        end
        if !have_x
            @warn "Optim trace has no x metadata; skipping this method's contour path."
        end
    end
    return (x=x,iterations=Optim.iterations(result),residual=nr,
            converged=nr<TOL,package_converged=Optim.converged(result),
            history=history,values=values,path=path)
end
function problem5(io, previous_runs)
    report(io,"\nPROBLEM 5: Optim.jl Adam and BFGS")
    report(io,"Optim version: $(Base.pkgversion(Optim))")
    results=[]
    for alpha in ADAM_ALPHAS
        r=optim_run(Optim.Adam(alpha=alpha))
        push!(results,r)
        showresult(io,"Adam alpha=$alpha",r)
        report(io,"  Optim.converged = $(r.package_converged)")
    end
    savefigure(tuning_plot(ADAM_ALPHAS,results;title="Problem 5: Adam step-size trials"),"05_adam_tuning")
    ok=findall(r -> r.converged,results)
    runs=Tuple{String,Any}[(label,r) for (label,r) in previous_runs]
    if !isempty(ok)
        bestidx=ok[argmin([results[i].iterations for i in ok])]
        alpha=ADAM_ALPHAS[bestidx]
        adam=optim_run(Optim.Adam(alpha=alpha);record=true)
        showresult(io,"Best Adam alpha=$alpha",adam)
        push!(runs,("Adam (alpha=$alpha)",adam))
    else
        report(io,"No Adam trial met the required gradient tolerance; no successful count to report.")
    end
    bfgs=optim_run(Optim.BFGS();record=true)
    showresult(io,"BFGS",bfgs)
    report(io,"  Optim.converged = $(bfgs.package_converged)")
    push!(runs,("BFGS",bfgs))
    savefigure(convergence_plot(runs;title="Problems 4-5: gradient convergence"),"05_all_gradient_convergence")
    savefigure(convergence_plot(runs;title="Problems 4-5: objective convergence",objective=true),"05_all_objective_convergence")
    savefigure(rosen_contours(runs;title="Problems 4-5: optimization trajectories"),"05_all_paths")
    successful=filter(t -> t[2].converged,runs)
    if !isempty(successful)
        labels=[t[1] for t in successful]; counts=[t[2].iterations for t in successful]
        p=scatter(labels,counts, yscale=:log10, markersize=8, legend=false, ylabel="Iterations (log scale)",
              title="Successful methods: iteration counts", xrotation=20,size=(1000,600),dpi=170)
        savefigure(p,"05_iteration_comparison")
    end
    report(io,"\nUse the final residual and iteration counts above for your submission.")
end

function main()
    open(joinpath(OUT,"numerical_results.txt"),"w") do io
        report(io,"Written Work 5 | Julia $(VERSION) | tolerance=$TOL")
        problem2(io)
        runs=problem4(io)
        problem5(io,runs)
    end
    println("\nDone. Results and plots saved to: ",OUT)
end
main()
