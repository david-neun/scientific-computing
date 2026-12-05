using LinearAlgebra

let source = joinpath(@__DIR__,"04_wolfe_line_search.jl")
    isfile(source) || error("Missing file: $source\nKeep 04_wolfe_line_search.jl beside 06_lbfgs.jl inside capstone/.")
    isdefined(@__MODULE__, :strong_wolfe) || include(source)
end

"""At most m curvature pairs, stored oldest to newest. No dense n by n matrix."""
mutable struct LBFGSHistory
    n::Int
    m::Int
    s::Vector{Vector{Float64}}
    y::Vector{Vector{Float64}}
    rho::Vector{Float64}
    gamma::Float64
end

function LBFGSHistory(n::Integer,m::Integer)
    n > 0 || throw(ArgumentError("n must be positive."))
    m > 0 || throw(ArgumentError("m must be positive: it is the number of retained pairs."))
    return LBFGSHistory(Int(n),Int(m),Vector{Float64}[],Vector{Float64}[],Float64[],1.0)
end
Base.length(h::LBFGSHistory) = length(h.s)

function lbfgs_clear!(h::LBFGSHistory)
    empty!(h.s); empty!(h.y); empty!(h.rho)
    h.gamma = 1.0
    return h
end

"""
    lbfgs_store_pair!(history, s, y; curvature_tol=1e-12)

Retain an owned copy of a resolved positive-curvature pair. A full history
discards its OLDEST pair only after a new safe pair is ready. A skipped pair
does not evict existing information. The relative curvature guard matches
05_bfgs.jl. rho=1/(s'y), gamma=(s'y)/(y'y) must also be finite and positive.
"""
function lbfgs_store_pair!(
    h::LBFGSHistory, s::AbstractVector{<:Real}, y::AbstractVector{<:Real};
    curvature_tol::Real=1e-12,
)
    isfinite(curvature_tol) && 0 <= curvature_tol < 1 ||
        throw(ArgumentError("curvature_tol must be finite and lie in [0,1)."))
    length(s) == length(y) == h.n || throw(DimensionMismatch("Curvature vectors must match the history dimension."))
    ss,yy = Float64.(s),Float64.(y)
    all(isfinite,ss) && all(isfinite,yy) || throw(ArgumentError("Curvature vectors must contain finite Float64 values."))
    sy = dot(ss,yy)
    ns,ny = norm(ss),norm(yy)
    safe = isfinite(sy) && sy > 0 && isfinite(ns) && ns > 0 &&
           isfinite(ny) && ny > 0 && (sy/ns)/ny > curvature_tol
    safe || return (;status=:skipped_curvature,sy)
    rho = 1/sy
    # Equivalent to sy/dot(y,y), avoiding an unnecessary squared-norm overflow.
    gamma = (sy/ny)/ny
    if !isfinite(rho) || rho <= 0 || !isfinite(gamma) || gamma <= 0
        return (;status=:skipped_nonfinite,sy)
    end
    if length(h) == h.m
        popfirst!(h.s); popfirst!(h.y); popfirst!(h.rho)
    end
    push!(h.s,ss); push!(h.y,yy); push!(h.rho,rho)
    h.gamma = gamma
    return (;status=:stored,sy)
end

function check_lbfgs_scaling(scaling)
    scaling in (:curvature,:identity) ||
        throw(ArgumentError("scaling must be :curvature or :identity."))
end

"""
    lbfgs_product(history, g; scaling=:curvature)

Compute H*g by the L-BFGS two-loop recursion, without constructing H.
The first loop traverses NEWEST to OLDEST; the second reverses that order.
With scaling=:curvature, use gamma*I as the base, gamma=(s'y)/(y'y) from
the newest retained pair. Empty history uses I. scaling=:identity uses I
at every iteration and is useful for checking equivalence to full BFGS
when all pairs are retained. The returned product is NOT yet negated.

O(m*n) work and O(n+m) temporary storage. Intermediate overflow is left
visible in the result so the solver can clear the history and retry with
steepest descent. Callers must not modify the history's internal arrays.
"""
function lbfgs_product(h::LBFGSHistory,g::AbstractVector{<:Real};scaling::Symbol=:curvature)
    check_lbfgs_scaling(scaling)
    length(g) == h.n || throw(DimensionMismatch("Gradient and history dimensions must agree."))
    q = Float64.(g)
    all(isfinite,q) || throw(ArgumentError("g must contain finite Float64 values."))
    ell = length(h)
    a = zeros(ell)  # Recursion coefficients; these are NOT line-search steps.
    for i in ell:-1:1
        a[i] = h.rho[i]*dot(h.s[i],q)
        q .-= a[i].*h.y[i]
    end
    scale = scaling == :curvature ? h.gamma : 1.0
    r = scale.*q
    for i in 1:ell
        beta = h.rho[i]*dot(h.y[i],r)
        r .+= (a[i]-beta).*h.s[i]
    end
    return r
end

function lbfgs_checked_gradient(raw,n)
    raw isa AbstractVector{<:Real} || throw(ArgumentError("grad(x) must return a real vector."))
    length(raw) == n || throw(DimensionMismatch("grad(x) and x must have the same length."))
    g = Float64.(raw)
    all(isfinite,g) && isfinite(norm(g)) || error("Nonfinite gradient; inspect grad(x).")
    return g
end

"""
    lbfgs(f, grad, x0; m=5, scaling=:curvature, tol=1e-6,
          maxiter=1000, store_history=true, ...)

L-BFGS from scratch with a bounded history and the existing strong Wolfe
line search. The stopping rule is the same Euclidean norm as milestones
02-05. Only :converged means the gradient tolerance was reached; it is not
a global-minimum guarantee for arbitrary nonconvex objectives.

Unsafe pairs are skipped; a nonfinite/non-descent direction clears the
history before retrying with p=-g. Counters expose these safeguards. A
failed line search never applies a trial point. Accepted f/g values are
reused, and call counts include initialization. Gradient buffers are copied.

memory holds at most m pairs. stored_pairs counts total insertions over the
run; retained_pairs is the FINAL number held. No dense Hessian approximation
is allocated. Solver storage is O(m*n+n). Teaching trajectories add O(n*k)
storage; set store_history=false for memory comparisons.
"""
function lbfgs(
    f,grad,x0::AbstractVector{<:Real};
    m::Integer=5, scaling::Symbol=:curvature,
    tol::Real=1e-6, maxiter::Integer=1000, store_history::Bool=true,
    curvature_tol::Real=1e-12,
    alpha0::Real=1.0, alpha_max::Real=1024.0, growth::Real=2.0,
    c1::Real=1e-4, c2::Real=0.9,
    max_bracket::Integer=20, max_zoom::Integer=50,
)
    check_wolfe_parameters(alpha0,alpha_max,growth,c1,c2,max_bracket,max_zoom)
    check_lbfgs_scaling(scaling)
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive."))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative."))
    isfinite(curvature_tol) && 0 <= curvature_tol < 1 ||
        throw(ArgumentError("curvature_tol must be finite and lie in [0,1)."))
    isempty(x0) && throw(ArgumentError("x0 must not be empty."))
    x = Float64.(x0)
    all(isfinite,x) || throw(ArgumentError("x0 must contain finite Float64 values."))
    n = length(x)
    memory = LBFGSHistory(n,m)
    fx = f(x)
    fx isa Real || throw(ArgumentError("f(x) must return a real number."))
    isfinite(fx) || error("Nonfinite starting objective; inspect f(x0).")
    g = lbfgs_checked_gradient(grad(x),n)
    f_calls = g_calls = 1
    stored_pairs = skipped_pairs = resets = peak_pairs = iterations = 0
    status = :maxiter
    points = Vector{Float64}[]
    values = Float64[]
    gradient_norms = Float64[]
    steps = Float64[]
    directions = Vector{Float64}[]
    curvatures = Float64[]
    pair_statuses = Symbol[]
    retained_counts = Int[]

    for k in 0:maxiter
        iterations = k
        gnorm = norm(g)
        if store_history
            push!(points,copy(x)); push!(values,fx); push!(gradient_norms,gnorm)
            push!(retained_counts,length(memory))
        end
        if gnorm <= tol
            status = :converged
            break
        elseif k == maxiter
            break
        end
        p = -lbfgs_product(memory,g;scaling)
        slope = dot(g,p)
        if !all(isfinite,p) || !isfinite(slope) || slope >= 0
            lbfgs_clear!(memory)
            resets += 1
            p = -g
            slope = dot(g,p)
        end
        isfinite(slope) && slope < 0 || error("Cannot form a finite descent slope at iteration $k. Check the problem's scaling.")
        search = strong_wolfe(f,grad,x,p;fx,g,alpha0,alpha_max,growth,
                              c1,c2,max_bracket,max_zoom)
        f_calls += search.f_calls
        g_calls += search.g_calls
        if search.status != :accepted
            status = search.status
            break
        end
        g_new = lbfgs_checked_gradient(search.gradient,n)
        pair = lbfgs_store_pair!(memory,search.x-x,g_new-g;curvature_tol)
        if pair.status == :stored
            stored_pairs += 1
        else
            skipped_pairs += 1
        end
        peak_pairs = max(peak_pairs,length(memory))
        if store_history
            push!(steps,search.alpha); push!(directions,copy(p))
            push!(curvatures,pair.sy); push!(pair_statuses,pair.status)
        end
        x = search.x
        fx = search.value
        g = g_new
    end
    return (;x,value=fx,gradient_norm=norm(g),iterations,status,
              f_calls,g_calls,m,scaling,memory,stored_pairs,skipped_pairs,
              retained_pairs=length(memory),peak_pairs,resets,
              points,values,gradient_norms,steps,directions,curvatures,
              pair_statuses,retained_counts)
end
