using Pkg
using Printf

# Both 02_*.jl scripts belong directly inside capstone/.
solver_file = joinpath(@__DIR__, "02_gradient_descent.jl")
environment_dir = joinpath(@__DIR__, "visualizations")
project_file = joinpath(environment_dir, "Project.toml")

isfile(solver_file) || error("Missing solver: $solver_file\nSave both 02_*.jl files inside capstone/.")
isfile(project_file) || error("Missing environment: $project_file\nRestore visualizations/Project.toml from your repository.")

try
    Pkg.activate(environment_dir)
    Pkg.instantiate()
catch err
    err isa InterruptException && rethrow()
    @error "Could not prepare plotting packages. Read the original error below." environment=environment_dir
    rethrow()
end

using GLMakie
include(solver_file)
GLMakie.activate!()

# alpha=0.10 approaches smoothly; try 0.20 to see alternating steps.
step_size = 0.10
tolerance = 1e-6
problem = quadratic_example()
result = gradient_descent(problem.f, problem.grad, problem.x0;
                          alpha=step_size, tol=tolerance)

if result.status != :converged
    error("The run stopped with status $(result.status) after $(result.iterations) updates. Try alpha=0.10 or 0.20 for this viewer.")
end

point2(x) = Point2f(x[1], x[2])
point3(x) = Point3f(x[1], x[2], problem.f(x))
points2 = point2.(result.points)
points3 = point3.(result.points)

xs = range(-3.0, 3.0; length=41)
ys = range(-2.0, 2.0; length=41)
heights = [problem.f([u, v]) for u in xs, v in ys]

fig = Figure(size=(1150, 900), fontsize=16)
Label(fig[1, 1:2], "Gradient descent: repeated steps"; fontsize=25)

ax3 = Axis3(fig[2, 1]; title="Objective surface",
            xlabel="x₁", ylabel="x₂", zlabel="f(x)", aspect=(1, 1, 0.8))
ax2 = Axis(fig[2, 2]; title="Path across equal-height contours",
           xlabel="x₁", ylabel="x₂", aspect=DataAspect())

wireframe!(ax3, xs, ys, heights; color=(:gray, 0.4))
contour!(ax2, xs, ys, heights;
         levels=[0.5, 2.0, 4.0, 6.5, 10.0, 18.0], color=:gray)
limits!(ax2, -3, 3, -2, 2)

controls = SliderGrid(fig[3, 1:2],
    (label="Iteration k", range=0:result.iterations, startvalue=0, format="{:.0f}"))
iteration = controls.sliders[1].value

# The slider reveals an already computed path of actual optimizer iterates.
# Connecting segments are visual guides between the discrete points.
path2 = lift(k -> points2[1:(Int(k) + 1)], iteration)
path3 = lift(k -> points3[1:(Int(k) + 1)], iteration)
current2 = lift(k -> [points2[Int(k) + 1]], iteration)
current3 = lift(k -> [points3[Int(k) + 1]], iteration)

lines!(ax3, path3; color=:royalblue, linewidth=3)
scatter!(ax3, path3; color=:royalblue, markersize=5)
scatter!(ax3, current3; color=:darkorange, markersize=13)
scatter!(ax3, [points3[1]]; color=:black, marker=:rect, markersize=11)
scatter!(ax3, [Point3f(0, 0, 0)]; color=:black, marker=:cross, markersize=17)

lines!(ax2, path2; color=:royalblue, linewidth=3)
scatter!(ax2, path2; color=:royalblue, markersize=5)
scatter!(ax2, current2; color=:darkorange, markersize=13, label="Current iterate")
scatter!(ax2, [points2[1]]; color=:black, marker=:rect, markersize=11, label="Start")
scatter!(ax2, [Point2f(0, 0)]; color=:black, marker=:cross, markersize=17, label="Minimum")

axg = Axis(fig[4, 1:2]; title="Gradient norm decreases toward the stopping tolerance",
           xlabel="Iteration k", ylabel="‖∇f(xₖ)‖", yscale=log10, height=185)
# An exact zero has no logarithm; clip ONLY the displayed value if it occurs.
plot_norms = max.(result.gradient_norms, eps(Float64))
lines!(axg, 0:result.iterations, plot_norms; color=:royalblue, linewidth=2)
hlines!(axg, [tolerance]; color=:gray, linestyle=:dash)
current_norm = lift(k -> [Point2f(Int(k), plot_norms[Int(k) + 1])], iteration)
scatter!(axg, current_norm; color=:darkorange, markersize=12)

status_text = lift(iteration) do k
    i = Int(k) + 1
    x = result.points[i]
    @sprintf("α = %.2f   k = %d/%d   x = (%.5f, %.5f)   f = %.3e   ‖∇f‖ = %.3e",
             step_size, Int(k), result.iterations, x[1], x[2],
             result.values[i], result.gradient_norms[i])
end
Label(fig[5, 1:2], status_text; fontsize=15)
Legend(fig[6, 1:2], ax2; orientation=:horizontal, framevisible=false)
Label(fig[7, 1:2], "Move the iteration slider. Drag the 3D view to rotate it."; fontsize=14)

display(GLMakie.Screen(), fig)
