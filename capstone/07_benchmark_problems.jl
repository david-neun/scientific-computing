using LinearAlgebra
using Random

"""
Controlled SPD quadratic f(x)=x'Ax/2 with eigenvalues from 1 to kappa.
A=Q*Diagonal(lambda)*Q', Q=I-2*v*v' is an orthogonal Householder reflection.
We apply Q in O(n), so no dense problem matrix hides the solver's memory cost.
The same seed and n give the same Q for every condition number and method.
"""
function benchmark_quadratic(n::Integer,kappa::Real;seed::Integer=2026)
    n >= 2 || throw(ArgumentError("The quadratic benchmark requires n >= 2."))
    isfinite(kappa) && kappa >= 1 || throw(ArgumentError("kappa must be finite and at least 1."))
    seed >= 0 || throw(ArgumentError("seed must be nonnegative."))
    lambda = exp.(range(0,log(Float64(kappa));length=n))
    lambda[1],lambda[end] = 1.0,Float64(kappa)
    v = randn(MersenneTwister(seed+n),n)
    v ./= norm(v)
    reflect = x -> x-2*dot(v,x)*v
    f = x -> begin
        z=reflect(x)
        0.5*dot(z,lambda.*z)
    end
    grad = x -> reflect(lambda.*reflect(x))
    x0 = reflect(fill(1/sqrt(n),n)) # Unit norm; every eigenvector is excited.
    return (;problem="quadratic",n=Int(n),kappa=Float64(kappa),seed=Int(seed),
              f,grad,x0,xstar=zeros(n),fstar=0.0,lambda,reflector=v)
end

"""
Chained extended Rosenbrock:
sum((1-x[i])^2 + 100*(x[i+1]-x[i]^2)^2 for i=1:n-1).
Its known global minimum is f(ones(n))=0. This explicitly chooses the chained
variant, not a sum of independent two-variable Rosenbrock blocks.
"""
function benchmark_rosenbrock(n::Integer;seed::Integer=2026)
    n >= 2 || throw(ArgumentError("Rosenbrock requires n >= 2."))
    seed >= 0 || throw(ArgumentError("seed must be nonnegative."))
    f = x -> begin
        value=0.0
        for i in 1:n-1
            t=x[i+1]-x[i]^2
            value += (1-x[i])^2+100*t^2
        end
        value
    end
    grad = x -> begin
        g=zeros(n)
        for i in 1:n-1
            t=x[i+1]-x[i]^2
            g[i] += 2*(x[i]-1)-400*x[i]*t
            g[i+1] += 200*t
        end
        g
    end
    x0=[isodd(i) ? -1.2 : 1.0 for i in 1:n]
    return (;problem="chained_rosenbrock",n=Int(n),kappa=NaN,seed=Int(seed),
              f,grad,x0,xstar=ones(n),fstar=0.0)
end

function experiment_grid(profile::Symbol)
    profile in (:quick,:full) || throw(ArgumentError("profile must be :quick or :full."))
    sizes = profile == :quick ? [20] : [50,200]
    kappas = profile == :quick ? [1.0,10.0,100.0,1000.0] : [1.0,10.0,100.0,1000.0,10000.0]
    memories = profile == :quick ? [1,5,10] : [1,3,5,10,20]
    specs = [(problem="quadratic",n=n,kappa=k) for n in sizes for k in kappas]
    for n in (profile == :quick ? [50,200] : [500,1000])
        push!(specs,(problem="quadratic",n=n,kappa=100.0))
    end
    for n in (profile == :quick ? [2,10] : [2,10,50])
        push!(specs,(problem="chained_rosenbrock",n=n,kappa=NaN))
    end
    methods = [(method="GD_Wolfe",m=0),(method="BFGS",m=0)]
    append!(methods,[(method="LBFGS",m=m) for m in memories])
    return (;specs,methods)
end
