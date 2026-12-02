using LinearAlgebra

# Shared by the line search and its gradient-descent caller.
function check_armijo_parameters(alpha0, rho, c1, max_backtracks)
    isfinite(alpha0) && alpha0 > 0 ||
        throw(ArgumentError("alpha0 must be finite and positive."))
    isfinite(rho) && 0 < rho < 1 ||
        throw(ArgumentError("rho must lie strictly between 0 and 1."))
    isfinite(c1) && 0 < c1 < 1 ||
        throw(ArgumentError("c1 must lie strictly between 0 and 1."))
    max_backtracks >= 0 ||
        throw(ArgumentError("max_backtracks must be nonnegative."))
end

"""
    armijo_backtracking(f, x, p; fx, g, alpha0=1.0, rho=0.5,
                        c1=1e-4, max_backtracks=50, store_trials=false)

Try x + alpha*p, halving alpha by default until

    f(x + alpha*p) <= fx + c1*alpha*dot(g, p).

The caller supplies fx=f(x) and g=grad(x), avoiding repeated evaluations.
The direction must satisfy dot(g,p)<0. Nonfinite trial values are rejected;
exceptions thrown by f remain visible. There is no catch-all recovery.

On :accepted, alpha, x and value describe the accepted step. On
:max_backtracks or :stalled, alpha is zero and x/value describe the original
point. Always inspect status before taking a step. evaluations counts calls
to f during this search, excluding the supplied fx. A backtrack is one
reduction of alpha; at most max_backtracks+1 candidate steps are tried.

This is Armijo backtracking (Nocedal & Wright, Algorithm 3.1). It does NOT
enforce the Wolfe curvature condition; that is the next capstone milestone.
"""
function armijo_backtracking(
    f, x::AbstractVector{<:Real}, p::AbstractVector{<:Real};
    fx::Real,
    g::AbstractVector{<:Real},
    alpha0::Real=1.0,
    rho::Real=0.5,
    c1::Real=1e-4,
    max_backtracks::Integer=50,
    store_trials::Bool=false,
)
    check_armijo_parameters(alpha0, rho, c1, max_backtracks)
    isempty(x) && throw(ArgumentError("x must not be empty."))
    length(x) == length(p) == length(g) ||
        throw(DimensionMismatch("x, p and g must have the same length."))
    isfinite(fx) && all(isfinite, x) && all(isfinite, p) && all(isfinite, g) ||
        throw(ArgumentError("The starting point, objective, gradient and direction must be finite."))

    slope = dot(g, p)
    isfinite(slope) && slope < 0 ||
        throw(ArgumentError("p must give a finite negative slope: dot(g,p) < 0."))

    alpha = Float64(alpha0)
    isfinite(alpha) && alpha > 0 ||
        throw(ArgumentError("alpha0 must be representable as a positive finite Float64."))
    evaluations = 0
    trials = NamedTuple[]

    for j in 0:max_backtracks
        x_trial = x + alpha * p

        # A rounded-away step must not be mistaken for successful progress.
        if x_trial == x
            return (; status=:stalled, alpha=0.0, x=copy(x), value=fx,
                      backtracks=j, evaluations, trials)
        end

        value = Inf
        if all(isfinite, x_trial)
            value = f(x_trial)
            evaluations += 1
            value isa Real || throw(ArgumentError("f(x) must return a real number."))
        end

        bound = fx + c1 * alpha * slope
        accepted = isfinite(value) && value <= bound
        if store_trials
            push!(trials, (; alpha, value, bound, accepted))
        end

        if accepted
            return (; status=:accepted, alpha, x=x_trial, value,
                      backtracks=j, evaluations, trials)
        end
        alpha *= rho
    end

    # No failed candidate is applied to the iterate.
    return (; status=:max_backtracks, alpha=0.0, x=copy(x), value=fx,
              backtracks=max_backtracks, evaluations, trials)
end
