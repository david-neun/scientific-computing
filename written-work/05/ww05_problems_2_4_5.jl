using LinearAlgebra, Printf
const TOL = 1e-6
const LIMIT = 1_000_000

# Problem 2: solve a nonlinear system, without forming an inverse.
function root_newton(A, b; tol=TOL, maxiter=100)
    x = zeros(length(b))
    for k in 0:maxiter
        r = A*x + x.^3 + b
        nr = norm(r, Inf)
        if nr < tol || k == maxiter || !isfinite(nr)
            return (x=x, iterations=k, residual=nr, converged=nr < tol)
        end
        J = A + Diagonal(3 .* x.^2)
        x += J \ (-r)
    end
end
println("PROBLEM 2")
for b in ([4.0], [-12.0], [-3.0,-1.0], [1.0,2.0], [1.0,-2.0,3.0,-4.0,5.0], Float64.(1:10))
    n = length(b)
    A = SymTridiagonal(fill(2.0,n), ones(n-1))
    result = root_newton(A,b)
    println("n=",n," b=",b," ",result)
end

# Problems 4 and 5: Rosenbrock with a=1, b=100.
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
function minimize_rosen(; method=:newton, alpha=0.001, tol=TOL, maxiter=LIMIT)
    x = zeros(2)
    for k in 0:maxiter
        grad = g(x)
        nr = norm(grad,Inf)
        if nr < tol || k == maxiter || !isfinite(nr)
            return (x=x, iterations=k, residual=nr, converged=nr < tol)
        end
        if method == :newton
            x += H(x) \ (-grad)
        else
            x -= alpha*grad
        end
    end
end
println("\nPROBLEM 4(c)")
println("Newton: ", minimize_rosen(method=:newton))
best = nothing
for alpha in (0.0005,0.001,0.0015,0.0018,0.0019,0.00195,0.00199,0.002,0.0021,0.0025,0.003)
    r = minimize_rosen(method=:gd, alpha=alpha)
    println("alpha=",alpha," ",r)
    if r.converged && (isnothing(best) || r.iterations < best.result.iterations)
        global best = (alpha=alpha,result=r)
    end
end
println("Best tested: ",best)
println("\nPROBLEM 4(d)")
lambda = eigvals(Symmetric(H([1.0,1.0])))
alpha_star = 2/sum(lambda)
println("Eigenvalues: ",lambda," alpha*=",alpha_star)
println(minimize_rosen(method=:gd,alpha=alpha_star))

# Problem 5: install Optim once with julia -e 'using Pkg; Pkg.add("Optim")'
# Use the professor's Optim.Options and verify the actual final gradient norm.
using Optim
println("\nPROBLEM 5 (Optim.jl)")
println("Optim version: ", Base.pkgversion(Optim))
options = Optim.Options(g_tol=TOL, iterations=LIMIT)
function report_optim(result)
    x = Optim.minimizer(result)
    nr = norm(g(x),Inf)
    return (x=x, iterations=Optim.iterations(result), residual=nr,
            meets_tolerance=nr<TOL, package_converged=Optim.converged(result))
end
best_adam = nothing
for alpha in (0.0005,0.001,0.002,0.003,0.005,0.01,0.02,0.03,0.05)
    result = optimize(f,g!,zeros(2),Adam(alpha=alpha),options)
    r = report_optim(result)
    println("Adam alpha=",alpha," ",r)
    if r.meets_tolerance && (isnothing(best_adam) || r.iterations < best_adam.result.iterations)
        global best_adam = (alpha=alpha,result=r)
    end
end
println("Best Adam: ",best_adam)
println("BFGS: ",report_optim(optimize(f,g!,zeros(2),BFGS(),options)))
