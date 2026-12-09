using LinearAlgebra
using Printf
using Dates
using SHA

for (filename, symbol) in (("06_lbfgs.jl", :lbfgs), ("05_bfgs.jl", :bfgs))
    source = joinpath(@__DIR__, filename)
    isfile(source) || error("Missing $source. Keep the 04–06 solver files in capstone/.")
    isdefined(@__MODULE__, symbol) || include(source)
end

# Nocedal (1980), Table I, printed p. 780. These are FUNCTION evaluations,
# not iterations. Read from the scanned table: the Wood BFGS entry is 45.
const PAPER_WOOD_COUNTS = Dict(3 => 74, 4 => 67, 8 => 56)
const PAPER_WOOD_BFGS_COUNT = 45
const PAPER_URL = "https://courses.grainger.illinois.edu/ece544na/fa2014/nocedal80.pdf"
const WOOD_DEFINITION_URL = "https://ceres-solver.googlesource.com/ceres-solver/+/refs/tags/2.1.0/examples/more_garbow_hillstrom.cc"

"""Standard four-variable Wood objective, with its unique zero at ones(4)."""
function paper_wood(x)
    length(x) == 4 || throw(DimensionMismatch("Wood requires four variables."))
    a, b = x[2] - x[1]^2, x[4] - x[3]^2
    c, d = x[2] + x[4] - 2, x[2] - x[4]
    return 100a^2 + (1-x[1])^2 + 90b^2 + (1-x[3])^2 + 10c^2 + d^2/10
end

function paper_wood_gradient(x)
    length(x) == 4 || throw(DimensionMismatch("Wood requires four variables."))
    a, b = x[2] - x[1]^2, x[4] - x[3]^2
    c, d = x[2] + x[4] - 2, x[2] - x[4]
    return [-400x[1]*a + 2(x[1]-1), 200a + 20c + d/5,
            -360x[3]*b + 2(x[3]-1), 180b + 20c - d/5]
end

"""
One-time base-scaling sensitivity check for the Wood comparison.

Section 5 scales H0 after the first iteration. Starting from I, retain
gamma = (s0'y0)/(y0'y0) thereafter. Reuse our tested two-loop recursion,
curvature storage, and strong Wolfe search. The existing 06 solver remains
unchanged and continues to scale from the newest pair at every iteration.

This is NOT a reconstruction of the historical program: our search uses
bisection and can accept its first trial; the paper used safeguarded cubic
interpolation and at least two trials for SQN. All differences are reported.
"""
function paper_wood_once(f, grad; m::Integer, tol=1e-8, maxiter::Integer=20000)
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be positive and finite."))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative."))
    x = [-3.0, -1.0, -3.0, -1.0]
    g, fx = grad(x), f(x)
    h = LBFGSHistory(4, m)
    fc = gc = 1
    iterations = stored_pairs = skipped_pairs = resets = peak_pairs = 0
    frozen_gamma = 1.0
    has_scale = false
    status = :maxiter
    points, values = [copy(x)], [fx]
    steps, base_scales = Float64[], Float64[]
    directions = Vector{Float64}[]
    for k in 0:maxiter
        if norm(g) <= tol
            status = :converged
            break
        end
        k == maxiter && break
        p = -lbfgs_product(h, g; scaling=:curvature)
        slope = dot(g, p)
        if !all(isfinite, p) || !isfinite(slope) || slope >= 0
            lbfgs_clear!(h)
            h.gamma = frozen_gamma
            resets += 1
            p = -g
        end
        search = strong_wolfe(f, grad, x, p; fx, g, alpha0=1.0,
                             alpha_max=1024.0, c1=1e-4, c2=0.9,
                             growth=2.0, max_bracket=20, max_zoom=50)
        fc += search.f_calls
        gc += search.g_calls
        if search.status != :accepted
            status = search.status
            break
        end
        gn = lbfgs_checked_gradient(search.gradient, 4)
        pair = lbfgs_store_pair!(h, search.x-x, gn-g; curvature_tol=1e-12)
        if pair.status == :stored
            stored_pairs += 1
            if !has_scale
                frozen_gamma = h.gamma
                has_scale = true
            end
        else
            skipped_pairs += 1
        end
        h.gamma = frozen_gamma
        peak_pairs = max(peak_pairs, length(h))
        x, g, fx = search.x, gn, search.value
        iterations += 1
        push!(points, copy(x)); push!(values, fx)
        push!(steps, search.alpha); push!(directions, copy(p))
        push!(base_scales, frozen_gamma)
    end
    return (; x, value=fx, gradient_norm=norm(g), iterations, status,
              f_calls=fc, g_calls=gc, memory=h, retained_pairs=length(h),
              stored_pairs, skipped_pairs, resets, peak_pairs, frozen_gamma,
              points, values, steps, directions, base_scales)
end

# Independent post-run checks use uncounted callbacks, outside the solver.
function paper_wolfe_checks(r; c1=1e-4, c2=0.9)
    checks = Bool[]
    for k in eachindex(r.steps)
        x, xn, p, a = r.points[k], r.points[k+1], r.directions[k], r.steps[k]
        slope = dot(paper_wood_gradient(x), p)
        bound = paper_wood(x) + c1*a*slope
        endpoint = dot(paper_wood_gradient(xn), p)
        slack = 64eps(Float64)*max(1.0, abs(bound), abs(slope))
        push!(checks, a > 0 && slope < 0 && paper_wood(xn) <= bound + slack &&
                      abs(endpoint) <= c2*abs(slope) + slack &&
                      isapprox(xn, x+a*p; rtol=1e-13, atol=1e-14))
    end
    return length(checks) == r.iterations && all(checks)
end

function paper_wood_case(method::Symbol, m::Integer=0)
    method in (:BFGS, :LBFGS_current, :SQN_once) || throw(ArgumentError("Unknown method."))
    method == :BFGS || haskey(PAPER_WOOD_COUNTS, m) || throw(ArgumentError("Use m=3,4,8."))
    fc, gc = Ref(0), Ref(0)
    f = x -> (fc[] += 1; paper_wood(x))
    grad = x -> (gc[] += 1; paper_wood_gradient(x))
    x0 = [-3.0, -1.0, -3.0, -1.0]
    common = (;tol=1e-8, maxiter=20000, alpha_max=1024.0, store_history=true)
    r = method == :BFGS ? bfgs(f, grad, x0; common...) :
        method == :LBFGS_current ? lbfgs(f, grad, x0; common..., m) :
        paper_wood_once(f, grad; m)
    f_final, gnorm = paper_wood(r.x), norm(paper_wood_gradient(r.x))
    error_inf = norm(r.x .- 1, Inf)
    verified = r.status == :converged && gnorm <= 1e-8 && f_final <= 1e-16 && error_inf <= 1e-6
    published = method == :BFGS ? PAPER_WOOD_BFGS_COUNT : PAPER_WOOD_COUNTS[m]
    scaling = method == :BFGS ? "identity_initial_matrix" :
              method == :LBFGS_current ? "newest_pair_each_iteration" : "first_pair_once"
    counts_match = r.f_calls == fc[] && r.g_calls == gc[]
    row = (;problem="Wood", method=string(method), m, base_scaling=scaling,
           paper_f_calls=published, updates=r.iterations, f_calls=r.f_calls,
           g_calls=r.g_calls, difference_from_paper=r.f_calls-published,
           status=string(r.status), f_final, gradient_norm=gnorm,
           solution_error_inf=error_inf, known_minimum_reached=verified,
           retained_pairs=method == :BFGS ? 0 : r.retained_pairs,
           callback_counts_match=counts_match, all_steps_strong_wolfe=paper_wolfe_checks(r))
    return (;row, result=r)
end

"""Deterministic SPD quadratic with distinct eigenvalues 1:n and all modes excited."""
function paper_quadratic(n::Integer)
    n >= 2 || throw(ArgumentError("n must be at least 2."))
    v = collect(1.0:n)
    v ./= norm(v)
    Q = Matrix{Float64}(I,n,n) - 2v*v'
    # Store exact symmetry despite roundoff in the dense matrix products.
    A = Matrix(Symmetric(Q*Diagonal(collect(1.0:n))*Q'))
    return (; A, x0=Q*ones(n))
end

# Independent CG reference; H0=I means ordinary CG is the relevant PCG.
function paper_cg_trace(A, x0; rtol=1e-12)
    x = copy(x0)
    residual = -A*x
    direction = copy(residual)
    rr = dot(residual, residual)
    threshold = rtol*sqrt(rr)
    points = [copy(x)]
    for k in 1:length(x)
        norm(residual) <= threshold && break
        Ad = A*direction
        a = rr/dot(direction, Ad)
        x += a*direction
        next_residual = residual-a*Ad
        next_rr = dot(next_residual, next_residual)
        push!(points, copy(x))
        direction = next_residual + (next_rr/rr)*direction
        residual, rr = next_residual, next_rr
    end
    return points
end

"""
Numerical check of Nocedal (1980), §3, p. 778, equation (17): SQN with a
FIXED positive-definite base and EXACT line minimization follows PCG and
terminates within n steps on an SPD quadratic in exact arithmetic.

Only this separate verification driver uses alpha=-(g'p)/(p'Ap). The main
optimization experiments still use the required strong Wolfe search.
"""
function paper_quadratic_check(n::Integer, m::Integer)
    problem = paper_quadratic(n)
    A, x = problem.A, copy(problem.x0)
    g = A*x
    initial_gnorm = norm(g)
    h = LBFGSHistory(n,m)
    points = [copy(x)]
    directions = Vector{Float64}[]
    max_secant = 0.0
    for k in 1:n
        norm(g) <= 1e-12*initial_gnorm && break
        p = -lbfgs_product(h,g;scaling=:identity)
        a = -dot(g,p)/dot(p,A*p)
        xn = x+a*p
        gn = A*xn
        pair = lbfgs_store_pair!(h,xn-x,gn-g)
        pair.status == :stored || error("Unexpected curvature rejection in theorem check.")
        # Equation (6): H*y=s in the retained conjugate directions.
        for j in 1:length(h)
            residual = norm(lbfgs_product(h,h.y[j];scaling=:identity)-h.s[j]) / (1+norm(h.s[j]))
            max_secant = max(max_secant,residual)
        end
        x,g = xn,gn
        push!(points,copy(x)); push!(directions,p)
    end
    reference = paper_cg_trace(A,problem.x0)
    same_length = length(points) == length(reference)
    cg_error = same_length ? maximum(norm(points[k]-reference[k])/(1+norm(reference[k])) for k in eachindex(points)) : Inf
    conjugacy = 0.0
    for i in eachindex(directions), j in 1:i-1
        pi,pj = directions[i],directions[j]
        residual = abs(dot(pi,A*pj))/sqrt(dot(pi,A*pi)*dot(pj,A*pj))
        conjugacy = max(conjugacy,residual)
    end
    updates = length(points)-1
    relative_gradient = norm(g)/initial_gnorm
    verified = updates <= n && relative_gradient <= 1e-12 && cg_error <= 1e-11 &&
               conjugacy <= 1e-10 && max_secant <= 1e-10 && length(h) <= m
    return (;n,m,predicted_max_updates=n,updates,gradient_norm=norm(g),
             relative_gradient,solution_norm=norm(x),
             cg_max_relative_iterate_difference=cg_error,
             max_normalized_conjugacy=conjugacy,max_retained_secant_residual=max_secant,
             retained_pairs=length(h),theorem_check_passed=verified)
end

function paper_write_csv(path, rows)
    isempty(rows) && throw(ArgumentError("Cannot write an empty table."))
    open(path,"w") do io
        println(io,join(string.(keys(first(rows))),","))
        for row in rows
            println(io,join(string.(values(row)),","))
        end
    end
end

function run_paper_reproduction(;output=nothing)
    BLAS.set_num_threads(1)
    stamp = Dates.format(now(UTC),"yyyymmdd_HHMMSS")
    destination = output === nothing ? joinpath(@__DIR__,"results","09","paper_"*stamp) : abspath(output)
    ispath(destination) && error("Output already exists: $destination. Choose a fresh directory.")
    mkpath(destination)
    wood_rows = [paper_wood_case(:BFGS).row]
    for method in (:LBFGS_current,:SQN_once), m in (3,4,8)
        push!(wood_rows,paper_wood_case(method,m).row)
    end
    quadratic_rows = [paper_quadratic_check(n,m) for n in (4,8,12) for m in (1,3,5)]
    paper_write_csv(joinpath(destination,"wood_comparison.csv"),wood_rows)
    paper_write_csv(joinpath(destination,"quadratic_termination.csv"),quadratic_rows)
    open(joinpath(destination,"metadata.txt"),"w") do io
        println(io,"UTC timestamp: ",now(UTC))
        println(io,"Julia: ",VERSION,"; platform: ",Sys.MACHINE)
        println(io,"Julia threads: ",Threads.nthreads(),"; BLAS threads: ",BLAS.get_num_threads())
        println(io,"CPU: ",Sys.CPU_NAME,"; BLAS: ",BLAS.get_config())
        println(io,"Source: ",PAPER_URL,"; Table I p. 780; settings p. 781; theorem p. 778.")
        println(io,"Wood definition and start: ",WOOD_DEFINITION_URL,"; TestProblem14.")
        println(io,"Wood: x0=[-3,-1,-3,-1]; norm(gradient)<=1e-8; maxiter=20000; Float64.")
        println(io,"Wolfe: c1=1e-4; c2=0.9; alpha0=1; alpha_max=1024; growth=2; bracket=20; zoom=50.")
        println(io,"Current search: bisection; first trial may be accepted. Paper: safeguarded cubic; >=2 trials for SQN.")
        println(io,"Current L-BFGS: newest-pair scaling. SQN_once: first-pair scaling retained thereafter.")
        println(io,"Counts include initial f/g callbacks; independent verification is excluded.")
        println(io,"No historical count is used to choose steps, parameters, stopping, or expected measured counts.")
        println(io,"Quadratics: A=Q*diag(1:n)*Q'; Q=I-2vv'; v=(1:n)/norm(1:n); x0=Q*ones(n).")
        println(io,"Quadratic-only driver: fixed H0=I; analytic exact line minimizer; relative gradient threshold 1e-12.")
        println(io,"These additional runs are separate from the 105-case Mac M3 experiment; no runtime comparison is made.")
        for filename in ("04_wolfe_line_search.jl","05_bfgs.jl","06_lbfgs.jl","09_paper_reproduction.jl","09_paper_reproduction_tests.jl")
            p=joinpath(@__DIR__,filename)
            isfile(p) && println(io,"SHA256 ",filename," ",bytes2hex(sha256(read(p))))
        end
    end
    open(joinpath(destination,"summary.md"),"w") do io
        println(io,"# Direct checks against Nocedal (1980)\n")
        println(io,"Published source: [Nocedal (1980), Table I and Sections 3–5](",PAPER_URL,").\n")
        println(io,"## Wood function: function-evaluation counts\n")
        println(io,"| Method | Published | Measured | Difference | Verified minimum |")
        println(io,"|---|---:|---:|---:|---|")
        for r in wood_rows
            label = r.method == "BFGS" ? "BFGS" : r.method*" m="*string(r.m)
            println(io,"| ",label," | ",r.paper_f_calls," | ",r.f_calls," | ",r.difference_from_paper," | ",r.known_minimum_reached," |")
        end
        println(io,"\nThe published decrease 74 → 67 → 56 as m increases is a qualitative target. Exact historical counts are not reproduced. Both scaling variants and every measured count are reported; the one-time-scaling variant is a sensitivity check, not the original historical program.")
        println(io,"\nThe current method changes base scaling each iteration. The one-time variant follows the paper's stated initial scaling, but both use our bisection search and may accept the first trial. The paper used cubic interpolation and required two trials for SQN. Its original code and hardware were not recreated. Differences cannot be attributed to one cause from this experiment.\n")
        println(io,"## Quadratic termination: equation (17), p. 778\n")
        println(io,"| n | m | Updates (prediction: ≤n) | Relative gradient | Max relative CG iterate difference | Passed |")
        println(io,"|---:|---:|---:|---:|---:|---|")
        for r in quadratic_rows
            @printf(io,"| %d | %d | %d | %.3e | %.3e | %s |\n",r.n,r.m,r.updates,r.relative_gradient,r.cg_max_relative_iterate_difference,string(r.theorem_check_passed))
        end
        println(io,"\nThis is numerical evidence for a published mathematical result under its stated assumptions, not a proof or a claim of finite termination with the inexact Wolfe search. See the CSV for conjugacy and retained secant residuals.")
    end
    println("Wood comparison: published f calls versus measured f calls")
    for r in wood_rows
        @printf("%-15s m=%d  paper=%4d  measured=%4d  |g|=%.3e  %s\n",r.method,r.m,r.paper_f_calls,r.f_calls,r.gradient_norm,r.status)
    end
    println("Quadratic termination checks: ",count(r->r.theorem_check_passed,quadratic_rows),"/",length(quadratic_rows))
    println("Results: ",destination)
    all(r->r.known_minimum_reached && r.callback_counts_match && r.all_steps_strong_wolfe,wood_rows) || error("A Wood verification failed; inspect saved results.")
    all(r->r.theorem_check_passed,quadratic_rows) || error("A theorem check failed; inspect saved results.")
    return (;destination,wood_rows,quadratic_rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) || (length(ARGS)==2 && ARGS[1]=="--output") || error("Usage: julia 09_paper_reproduction.jl [--output NEW_DIRECTORY]")
    run_paper_reproduction(;output=isempty(ARGS) ? nothing : ARGS[2])
end
