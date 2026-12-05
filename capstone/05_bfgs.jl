using LinearAlgebra

let source = joinpath(@__DIR__, "04_wolfe_line_search.jl")
    isfile(source) || error("Missing file: $source\nKeep 04_wolfe_line_search.jl beside 05_bfgs.jl inside capstone/.")
    # A comparison script may already have loaded the same line search.
    isdefined(@__MODULE__, :strong_wolfe) || include(source)
end

"""
    bfgs_inverse_update(H, s, y; curvature_tol=1e-12)

Update an approximation H to the INVERSE Hessian using s = x_new-x and
y = g_new-g. H is assumed positive definite; symmetry and finite entries
are checked here. Positive definiteness is not tested by a cubic-cost
factorization at every iteration.

Require positive, sufficiently resolved curvature:
    dot(s,y) / (norm(s)*norm(y)) > curvature_tol.
This relative test does not reject a pair merely because its magnitude is
small. An unsafe pair or nonfinite update leaves H unchanged and returns a
skip status. Inputs are never modified.

The expanded rank-two formula takes O(n^2) work and storage. We do not form
V*H*V' with dense matrix products, compute an inverse, or use a true Hessian.
"""
function bfgs_inverse_update(
    H::AbstractMatrix{<:Real}, s::AbstractVector{<:Real}, y::AbstractVector{<:Real};
    curvature_tol::Real=1e-12,
)
    isfinite(curvature_tol) && 0 <= curvature_tol < 1 ||
        throw(ArgumentError("curvature_tol must be finite and lie in [0,1)."))
    n = length(s)
    n > 0 || throw(ArgumentError("Curvature vectors must not be empty."))
    size(H) == (n,n) && length(y) == n ||
        throw(DimensionMismatch("H must be n by n and s, y must have length n."))
    issymmetric(H) || throw(ArgumentError("H must be symmetric."))
    all(isfinite,H) && all(isfinite,s) && all(isfinite,y) ||
        throw(ArgumentError("H, s and y must contain finite values."))
    sy = dot(s,y)
    ns, ny = norm(s), norm(y)
    safe = isfinite(sy) && sy > 0 && isfinite(ns) && ns > 0 &&
           isfinite(ny) && ny > 0 && (sy/ns)/ny > curvature_tol
    safe || return (; H=copy(H), status=:skipped_curvature, sy)

    v = H*y
    yHy = dot(y,v)
    rho = 1/sy
    coefficient = (1 + yHy/sy)/sy
    if !all(isfinite,v) || !isfinite(yHy) || !isfinite(rho) || !isfinite(coefficient)
        return (; H=copy(H), status=:skipped_nonfinite, sy)
    end
    next_H = Matrix{Float64}(undef,n,n)
    # H_new = H + ((1 + y'H*y/(s'y))/(s'y))*s*s'
    #             - (H*y*s' + s*y'*H)/(s'y).
    # Fill one triangle and mirror it to retain exact stored symmetry.
    for j in 1:n, i in 1:j
        entry = H[i,j] + coefficient*s[i]*s[j] - rho*(v[i]*s[j]+s[i]*v[j])
        next_H[i,j] = entry
        next_H[j,i] = entry
    end
    all(isfinite,next_H) || return (; H=copy(H), status=:skipped_nonfinite, sy)
    return (; H=next_H, status=:updated, sy)
end

# Validate and own gradient values even if a callback reuses its work buffer.
function bfgs_checked_gradient(raw, n)
    raw isa AbstractVector{<:Real} || throw(ArgumentError("grad(x) must return a real vector."))
    length(raw) == n || throw(DimensionMismatch("grad(x) and x must have the same length."))
    g = Float64.(raw)
    all(isfinite,g) && isfinite(norm(g)) || error("Nonfinite gradient; inspect grad(x).")
    return g
end

"""
    bfgs(f, grad, x0; tol=1e-6, maxiter=1000, store_history=true, ...)

Full BFGS from scratch, with H0=I and the existing strong Wolfe search.
H approximates the inverse Hessian. Direction p=-H*g; step x_new=x+alpha*p.
The gradient stopping rule is the same Euclidean norm as milestones 02-04.

Only :converged means norm(grad(x)) <= tol. :maxiter or a line-search failure
status never claims convergence; failed trial points are not applied.
Nonfinite callback results at the current iterate raise explanatory errors.
An invalid descent direction resets H to I; unsafe curvature skips the
matrix update. Counters expose both safeguards. A skipped matrix update
does not undo an already accepted Wolfe step.

Function and gradient call counts include initialization; accepted values
are reused. iterations counts accepted POINT updates, matrix_updates counts
successful H updates. Disable history for memory comparisons: the solver
uses O(n^2) memory, while teaching history adds O(n*iterations). No sequence
of dense Hessian approximations is stored.
"""
function bfgs(
    f, grad, x0::AbstractVector{<:Real};
    tol::Real=1e-6, maxiter::Integer=1000, store_history::Bool=true,
    curvature_tol::Real=1e-12,
    alpha0::Real=1.0, alpha_max::Real=64.0, growth::Real=2.0,
    c1::Real=1e-4, c2::Real=0.9,
    max_bracket::Integer=20, max_zoom::Integer=50,
)
    check_wolfe_parameters(alpha0,alpha_max,growth,c1,c2,max_bracket,max_zoom)
    isfinite(tol) && tol > 0 || throw(ArgumentError("tol must be finite and positive."))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative."))
    isfinite(curvature_tol) && 0 <= curvature_tol < 1 ||
        throw(ArgumentError("curvature_tol must be finite and lie in [0,1)."))
    isempty(x0) && throw(ArgumentError("x0 must not be empty."))
    x = Float64.(x0)
    all(isfinite,x) || throw(ArgumentError("x0 must contain finite Float64 values."))
    n = length(x)
    fx = f(x)
    fx isa Real || throw(ArgumentError("f(x) must return a real number."))
    isfinite(fx) || error("Nonfinite starting objective; inspect f(x0).")
    g = bfgs_checked_gradient(grad(x),n)
    f_calls = g_calls = 1
    H = Matrix{Float64}(I,n,n)
    matrix_updates = skipped_updates = resets = iterations = 0
    status = :maxiter
    points = Vector{Float64}[]
    values = Float64[]
    gradient_norms = Float64[]
    steps = Float64[]
    directions = Vector{Float64}[]
    curvatures = Float64[]
    update_statuses = Symbol[]

    for k in 0:maxiter
        iterations = k
        gnorm = norm(g)
        if store_history
            push!(points,copy(x)); push!(values,fx); push!(gradient_norms,gnorm)
        end
        if gnorm <= tol
            status = :converged
            break
        elseif k == maxiter
            break
        end

        p = -(H*g)
        slope = dot(g,p)
        # Roundoff can damage an approximation that is SPD in exact arithmetic.
        if !all(isfinite,p) || !isfinite(slope) || slope >= 0
            H = Matrix{Float64}(I,n,n)
            resets += 1
            p = -g
            slope = dot(g,p)
        end
        isfinite(slope) && slope < 0 || error("Cannot form a finite descent slope at iteration $k. Check the problem's scaling.")
        search = strong_wolfe(f,grad,x,p; fx,g,alpha0,alpha_max,growth,
                              c1,c2,max_bracket,max_zoom)
        f_calls += search.f_calls
        g_calls += search.g_calls
        if search.status != :accepted
            status = search.status
            break
        end

        g_new = bfgs_checked_gradient(search.gradient,n)
        s = search.x - x
        y = g_new - g
        update = bfgs_inverse_update(H,s,y; curvature_tol)
        H = update.H
        if update.status == :updated
            matrix_updates += 1
        else
            skipped_updates += 1
        end
        if store_history
            push!(steps,search.alpha); push!(directions,copy(p))
            push!(curvatures,update.sy); push!(update_statuses,update.status)
        end
        x = search.x
        fx = search.value
        g = g_new
    end
    return (; x, value=fx, gradient_norm=norm(g), iterations, status,
              f_calls, g_calls, inverse_hessian=H, matrix_updates,
              skipped_updates, resets, points, values, gradient_norms,
              steps, directions, curvatures, update_statuses)
end
