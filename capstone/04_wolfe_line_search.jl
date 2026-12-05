using LinearAlgebra

function check_wolfe_parameters(alpha0, alpha_max, growth, c1, c2, max_bracket, max_zoom)
    isfinite(alpha0) && alpha0 > 0 || throw(ArgumentError("alpha0 must be finite and positive."))
    isfinite(alpha_max) && alpha_max >= alpha0 || throw(ArgumentError("alpha_max must be finite and at least alpha0."))
    isfinite(growth) && growth > 1 || throw(ArgumentError("growth must be finite and greater than 1."))
    0 < c1 < c2 < 1 || throw(ArgumentError("Require 0 < c1 < c2 < 1."))
    max_bracket >= 1 || throw(ArgumentError("max_bracket must be positive."))
    max_zoom >= 1 || throw(ArgumentError("max_zoom must be positive."))
end

"""
    strong_wolfe(f, grad, x, p; fx, g, alpha0=1.0, alpha_max=64.0,
                 growth=2.0, c1=1e-4, c2=0.9, max_bracket=20,
                 max_zoom=50, store_trials=false)

Find an alpha satisfying BOTH strong Wolfe conditions:
    f(x + alpha*p) <= fx + c1*alpha*dot(g,p)
    abs(dot(grad(x + alpha*p),p)) <= c2*abs(dot(g,p))

The caller supplies fx=f(x), g=grad(x), and a descent direction p. Bracketing
can grow the step; zoom bisects a bracket. This follows the structure of
Nocedal & Wright Algorithms 3.5-3.6, using bisection inside zoom rather than
polynomial interpolation. It uses Julia Base and LinearAlgebra only.

Check status before applying the result. :accepted returns the trial point,
objective and gradient. On failure, alpha=0 and the original point/objective/
gradient are returned. Failure statuses are :max_bracket, :max_zoom,
:alpha_max, :stalled and :interval_too_small. Budgets prevent infinite loops.

f_calls/g_calls count actual callbacks during this search, excluding fx/g.
Gradients are skipped when Armijo fails, and accepted values are returned for
reuse. Nonfinite trials are rejected; exceptions from callbacks stay visible.
Trace curvature=false can mean not evaluated: inspect gradient_evaluated.
"""
function strong_wolfe(
    f, grad, x::AbstractVector{<:Real}, p::AbstractVector{<:Real};
    fx::Real,
    g::AbstractVector{<:Real},
    alpha0::Real=1.0,
    alpha_max::Real=64.0,
    growth::Real=2.0,
    c1::Real=1e-4,
    c2::Real=0.9,
    max_bracket::Integer=20,
    max_zoom::Integer=50,
    store_trials::Bool=false,
)
    check_wolfe_parameters(alpha0, alpha_max, growth, c1, c2, max_bracket, max_zoom)
    isempty(x) && throw(ArgumentError("x must not be empty."))
    length(x) == length(p) == length(g) || throw(DimensionMismatch("x, p and g must have the same length."))
    isfinite(fx) && all(isfinite,x) && all(isfinite,p) && all(isfinite,g) ||
        throw(ArgumentError("The starting point, objective, gradient and direction must be finite."))
    slope0 = dot(g, p)
    isfinite(slope0) && slope0 < 0 || throw(ArgumentError("Require a finite negative directional slope: dot(g,p) < 0."))

    alpha = Float64(alpha0)
    cap = Float64(alpha_max)
    isfinite(alpha) && alpha > 0 && isfinite(cap) || throw(ArgumentError("Step bounds must be positive finite Float64 values."))
    f_calls = 0
    g_calls = 0
    bracket_iterations = 0
    zoom_iterations = 0
    trials = NamedTuple[]

    # Failed probes never replace the caller's current iterate.
    failure(status) = (; status, alpha=0.0, x=copy(x), value=fx,
                       gradient=copy(g), slope=slope0, f_calls, g_calls,
                       bracket_iterations, zoom_iterations, trials)
    success(t) = (; status=:accepted, alpha=t.alpha, x=t.x, value=t.value,
                   gradient=t.gradient, slope=t.slope, f_calls, g_calls,
                   bracket_iterations, zoom_iterations, trials)

    function evaluate(a, phase)
        x_trial = x + a*p
        moved = x_trial != x
        value = Inf
        gradient = nothing
        slope = NaN
        gradient_evaluated = false
        valid_gradient = false

        if moved && all(isfinite, x_trial)
            value = f(x_trial)
            f_calls += 1
            value isa Real || throw(ArgumentError("f(x) must return a real number."))
        end

        bound = fx + c1*a*slope0
        armijo = moved && isfinite(value) && value <= bound
        if armijo
            gradient = grad(x_trial)
            g_calls += 1
            gradient_evaluated = true
            gradient isa AbstractVector{<:Real} || throw(ArgumentError("grad(x) must return a real vector."))
            length(gradient) == length(x) || throw(DimensionMismatch("grad(x) and x must have the same length."))
            if all(isfinite, gradient)
                slope = dot(gradient, p)
                valid_gradient = isfinite(slope)
            end
        end
        curvature = valid_gradient && abs(slope) <= c2*abs(slope0)
        if store_trials
            push!(trials, (; phase, alpha=a, value, bound, slope,
                           armijo, curvature, gradient_evaluated))
        end
        return (; alpha=a, x=x_trial, value, gradient, slope, armijo,
                  curvature, valid_gradient, moved)
    end

    # lo/hi are algorithmic endpoint labels, not necessarily numerical order.
    function zoom(lo, hi, value_lo)
        for j in 1:max_zoom
            zoom_iterations = j
            mid = 0.5*lo + 0.5*hi
            (mid == lo || mid == hi) && return failure(:interval_too_small)
            t = evaluate(mid, :zoom)
            t.moved || return failure(:stalled)

            if !t.armijo || !t.valid_gradient || t.value >= value_lo
                hi = mid
            else
                t.curvature && return success(t)
                # Preserve the bracket when the derivative changes sign.
                if t.slope * (hi - lo) >= 0
                    hi = lo
                end
                lo = mid
                value_lo = t.value
            end
        end
        return failure(:max_zoom)
    end

    previous_alpha = 0.0
    previous_value = fx
    for i in 1:max_bracket
        bracket_iterations = i
        t = evaluate(alpha, :bracket)
        t.moved || return failure(:stalled)

        if !t.armijo || !t.valid_gradient || (i > 1 && t.value >= previous_value)
            return zoom(previous_alpha, alpha, previous_value)
        end
        t.curvature && return success(t)
        if t.slope >= 0
            return zoom(alpha, previous_alpha, t.value)
        end

        # Sufficient decrease holds but the slope is still too negative.
        # Shortening alpha would move in the wrong direction for this test.
        alpha >= cap && return failure(:alpha_max)
        next_alpha = min(alpha*growth, cap)
        next_alpha > alpha || return failure(:interval_too_small)
        previous_alpha = alpha
        previous_value = t.value
        alpha = next_alpha
    end
    return failure(:max_bracket)
end
