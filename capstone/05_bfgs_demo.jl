using LinearAlgebra
using Printf

for filename in ("04_gradient_descent_wolfe.jl", "05_bfgs.jl")
    local source = joinpath(@__DIR__,filename)
    isfile(source) || error("Missing file: $source\nKeep the existing 02, 03, 04 and new 05 scripts directly inside capstone/.")
    include(source)
end

function bfgs_rosenbrock_example()
    f = x -> (1-x[1])^2 + 100*(x[2]-x[1]^2)^2
    grad = x -> [2*(x[1]-1)-400*x[1]*(x[2]-x[1]^2), 200*(x[2]-x[1]^2)]
    return (; f, grad, x0=[-1.2,1.0])
end

function run_bfgs_demo()
    q = quadratic_example()
    nf, ng = Ref(0), Ref(0)
    counted_f = x -> (nf[] += 1; q.f(x))
    counted_g = x -> (ng[] += 1; q.grad(x))
    fixed = gradient_descent(counted_f,counted_g,q.x0)
    armijo = gradient_descent_armijo(q.f,q.grad,q.x0; store_history=false)
    wolfe = gradient_descent_wolfe(q.f,q.grad,q.x0)
    quasi = bfgs(q.f,q.grad,q.x0)

    println("Same quadratic, starting point [2,1], Euclidean gradient tolerance 1e-6:")
    @printf("%-21s %8s %9s %9s %14s %14s\n", "method","updates","f calls","g calls","norm(grad)","status")
    @printf("%-21s %8d %9d %9d %14.6e %14s\n", "Fixed alpha=0.1",fixed.iterations,nf[],ng[],fixed.gradient_norm,string(fixed.status))
    for (label,r) in (("GD + Armijo",armijo),("GD + strong Wolfe",wolfe),("BFGS + strong Wolfe",quasi))
        @printf("%-21s %8d %9d %9d %14.6e %14s\n",label,r.iterations,r.f_calls,r.g_calls,r.gradient_norm,string(r.status))
    end
    println("\nBFGS trajectory (k counts completed point updates):")
    @printf("%3s %12s %12s %13s %13s\n","k","x1","x2","f(x)","norm(grad)")
    for k in 0:quasi.iterations
        x = quasi.points[k+1]
        @printf("%3d %12.6f %12.6f %13.6e %13.6e\n",k,x[1],x[2],quasi.values[k+1],quasi.gradient_norms[k+1])
    end
    if !isempty(quasi.steps)
        x0,x1 = quasi.points[1:2]
        g0,g1 = q.grad(x0),q.grad(x1)
        s,y = x1-x0,g1-g0
        H1 = bfgs_inverse_update(Matrix{Float64}(I,2,2),s,y).H
        println("\nThe first step is shared with GD because H0=I.")
        println("s = ",s,"; y = ",y,"; s'y = ",dot(s,y))
        println("H1 (inverse-Hessian approximation) = ",round.(H1;digits=6))
        @printf("Secant residual norm(H1*y-s): %.3e\n",norm(H1*y-s))
        println("Next GD direction:   ",-g1)
        println("Next BFGS direction: ",-(H1*g1))
    end
    println("Matrix updates: ",quasi.matrix_updates,"; skipped: ",quasi.skipped_updates,"; resets: ",quasi.resets)
    println("Final point: ",quasi.x)

    r = bfgs_rosenbrock_example()
    rosen = bfgs(r.f,r.grad,r.x0)
    println("\nAdditional nonlinear check: 2D Rosenbrock from [-1.2,1].")
    @printf("BFGS: updates=%d; norm(grad)=%.6e; f=%.6e; status=%s\n",rosen.iterations,rosen.gradient_norm,rosen.value,string(rosen.status))
    println("Final point: ",rosen.x)
    println("This small demonstration is not the final extended-Rosenbrock benchmark.")
    println("Iterations alone do not measure runtime; full BFGS stores an n by n matrix.")
    return (; fixed,armijo,wolfe,quasi,rosen)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_bfgs_demo()
end
