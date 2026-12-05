using LinearAlgebra
using Printf

for filename in ("05_bfgs_demo.jl","06_lbfgs.jl")
    local source = joinpath(@__DIR__,filename)
    isfile(source) || error("Missing file: $source\nKeep the 02-06 scripts directly inside capstone/.")
    include(source)
end

function print_lbfgs_row(label,r)
    @printf("%-24s %8d %9d %9d %14.6e %14s\n",label,r.iterations,r.f_calls,r.g_calls,r.gradient_norm,string(r.status))
end

function run_lbfgs_demo()
    q = quadratic_example()
    # Scaled L-BFGS directions can be short, requiring a larger multiplier.
    # Use the SAME cap for every method in this comparison.
    cap = 1024.0
    gd = gradient_descent_wolfe(q.f,q.grad,q.x0;alpha_max=cap)
    full = bfgs(q.f,q.grad,q.x0;alpha_max=cap)
    small = lbfgs(q.f,q.grad,q.x0;m=1,alpha_max=cap)
    limited = lbfgs(q.f,q.grad,q.x0;m=5,alpha_max=cap)
    identity = lbfgs(q.f,q.grad,q.x0;m=20,scaling=:identity,alpha_max=cap)
    println("Same quadratic, [2,1], strong Wolfe search and Euclidean gradient tolerance 1e-6:")
    println("Shared line-search cap alpha_max = ",cap)
    @printf("%-24s %8s %9s %9s %14s %14s\n","method","updates","f calls","g calls","norm(grad)","status")
    for (label,r) in (("GD + Wolfe",gd),("Full BFGS",full),("L-BFGS m=1",small),
                      ("L-BFGS m=5",limited),("L-BFGS m=20, base=I",identity))
        print_lbfgs_row(label,r)
    end
    println("\nDefault L-BFGS uses a curvature-scaled base gamma*I.")
    println("The identity-base check keeps all pairs and should closely match full BFGS.")
    for (label,r) in (("m=1",small),("m=5",limited))
        println(label,": inserted pairs=",r.stored_pairs,"; retained=",r.retained_pairs,
                "; peak retained=",r.peak_pairs,"; skipped=",r.skipped_pairs,"; resets=",r.resets)
    end
    println("Final point for m=5: ",limited.x)

    # Work through one pair. These a and beta are recursion coefficients,
    # not the alpha chosen by the line search.
    x0,x1 = full.points[1:2]
    s,y = x1-x0,q.grad(x1)-q.grad(x0)
    h = LBFGSHistory(2,5)
    lbfgs_store_pair!(h,s,y)
    g1 = q.grad(x1)
    a = h.rho[1]*dot(s,g1)
    qback = g1-a*y
    rbase = h.gamma*qback
    beta = h.rho[1]*dot(y,rbase)
    product = rbase+s*(a-beta)
    println("\nOne-pair two-loop calculation after the shared first step:")
    println("s = ",s,"; y = ",y)
    @printf("rho = %.9f; gamma = %.9f; a = %.9f; beta = %.9f\n",h.rho[1],h.gamma,a,beta)
    println("After backward loop q = ",qback)
    println("After base scaling r = ",rbase)
    println("After forward loop H*g = ",product)
    println("New direction p = -H*g = ",-product)

    rp = bfgs_rosenbrock_example()
    rf = bfgs(rp.f,rp.grad,rp.x0;alpha_max=cap)
    rl = lbfgs(rp.f,rp.grad,rp.x0;m=5,alpha_max=cap)
    println("\nNonlinear check: 2D Rosenbrock from [-1.2,1], same tolerance:")
    print_lbfgs_row("Full BFGS",rf)
    print_lbfgs_row("L-BFGS m=5",rl)
    println("L-BFGS final point: ",rl.x)
    println("L-BFGS retained ",rl.retained_pairs," pairs after ",rl.iterations," updates.")
    println("Largest accepted L-BFGS multiplier: ",maximum(rl.steps))

    println("\nIllustrative storage calculation, not an allocation or peak-memory measurement:")
    n,m = 10_000,10
    @printf("n=%d, m=%d: one dense Float64 matrix = %.1f MB; s/y vectors = %.1f MB.\n",n,m,8.0*n*n/1e6,16.0*n*m/1e6)
    println("This excludes rho, vector headers, workspace, callbacks and teaching history.")
    println("Use store_history=false for both solvers in the upcoming memory experiments.")
    println("Tiny examples do not determine the best m; the condition-number study comes next.")
    return (;gd,full,small,limited,identity,rosen_full=rf,rosen_limited=rl)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_lbfgs_demo()
end
