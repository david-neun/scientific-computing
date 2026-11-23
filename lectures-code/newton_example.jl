
# ----------------------------------------------------------------------------------
# An example on Newton's method to iteratively approximate a root f(x) = 0
# We'll test it for the function f(x) = Ax + exp(x)
# which has Jacobian J_f(x) = A * diag[exp(x)]
# ----------------------------------------------------------------------------------


# ----------------------
# Imports and functions

using LinearAlgebra, Random

"""
Computes Ax + exp(x) and stores the result in y
We'll later make a closure over 'A', so that
the function is only a function of x (and buffer y).
"""
function f!(y, x, A) # Computes y = Ax + exp(x) in-place
    mul!(y, A, x) # y = A*x
    @. y += exp(x)
    return y
end

"""
Computes Jacobian A + diag[exp(x)] and stores the result in J
We'll later make a closure over 'A', so that
the function is only a function of x (and buffer J).
"""
function jacobian!(J, x, A) # Computes the jacobian J = A + diag(exp(x))
    copyto!(J, A)
    for i in axes(A,2)
        J[i,i] += exp(x[i])
    end
    return J
end

"""
Netwon's root-finding method.
Parameters:
    x₀ : Initial guess to start the algorith
    f! : A function of the form f!(y, x) that computes y .= f(x)
    jacobian! : A function of the form jacobian!(J, x) that computes J .= jacobian(x)
    tol : Stopping criterion on the norm(f(x))
    max_iter : Maximum Newton iterations allowed
Return
    x : The estimated root
    iter : The number of Newton iterations evaluated
"""
function newton(x₀::AbstractVector{T}, f!::Function, jacobian!::Function; tol = 1e-6, max_iter = 100) where T

    n = length(x₀)
    
    y = similar(x₀)
    x = copy(x₀)
    step = similar(x₀)
    J = zeros(T, n, n)

    f!(y, x)

    iter = 0
    while norm(y) > tol && iter <= max_iter
        jacobian!(J, x)
        Jfact = lu!(J)
        ldiv!(step, Jfact, y)
        x .-= step
        f!(y, x)
        iter += 1
    end

    return x, iter

end

# ----------------------
# Test

# A n = 2 example

A = [2.0 -1.0; -1.0 2.0]

# Closures over A
f_!(y, x) = let A = A
    f!(y, x, A)
end
jacobian_!(J, x) = let A = A
    jacobian!(J, x, A)
end

x₀ = zeros(2)

x, iter = newton(x₀, f_!, jacobian_!; tol = 1e-10)

println("Found solution x=$x after $iter iterations which evaluates, f(x), to $(f_!(zeros(2), x))")


# A higher-dimensional example
# We'll want a SPD Jacobian to make sure we have a unique root
n = 1_000
Random.seed!(123)
Asqrt = randn(n,n);
A = Asqrt'*Asqrt; # SPD A, so jacobian A + diagm[exp(x)] will be SPD

# Closures over A
f_!(y, x) = let A = A
    f!(y, x, A)
end
jacobian_!(J, x) = let A = A
    jacobian!(J, x, A)
end

x₀ = zeros(n);

x, iter = newton(x₀, f_!, jacobian_!; tol = 1e-10);

println("Solution found after $iter iterations, and ||f(x)|| = $(norm(f_!(zeros(n), x)))")
