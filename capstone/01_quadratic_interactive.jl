# to run this file: 
# julia -i "$HOME/Desktop/sci-com/github-repo/scientific-computing/capstone/01_quadratic_interactive.jl"

using Pkg
using Printf

# Find files relative to this saved script.
script_dir = @__DIR__
objective_file = joinpath(script_dir, "01_quadratic.jl")
environment_dir = joinpath(script_dir, "visualizations")
project_file = joinpath(environment_dir, "Project.toml")

# Check the mathematical source file before loading it.
if !isfile(objective_file)
    error("""
    Cannot start: 01_quadratic.jl is missing.

    Expected location:
    $objective_file

    Keep both Julia scripts directly inside capstone/.
    """)
end

# Check the environment before activating it.
if !isfile(project_file)
    error("""
    Cannot start: the plotting environment is missing.

    Expected location:
    $project_file

    Restore visualizations/Project.toml from your repository.
    """)
end

# Select the correct environment and install missing dependencies.
try
    Pkg.activate(environment_dir)
    Pkg.instantiate()
catch err
    # Respect Ctrl+C.
    err isa InterruptException && rethrow()

    @error """
    Could not prepare the plotting environment.
    Read the original error below for the specific cause.
    If a download failed, check your connection and retry.
    """ environment=environment_dir

    rethrow()
end

using GLMakie

include(objective_file)
GLMakie.activate!()

# Every slider position explores one step from this same starting point.
x0 = [2.0, 1.0]
g0 = gradient(x0)

next_point(a) = x0 - a * g0

# Convert mathematical vectors into plotting coordinates.
point2(v) = Point2f(v[1], v[2])
point3(v) = Point3f(v[1], v[2], f(v))

# Evaluate the objective across a grid.
xs = range(-3.0, 3.0; length=41)
ys = range(-2.0, 2.0; length=41)

heights = [f([u, v]) for u in xs, v in ys]

# Create the window and its two plots.
fig = Figure(size=(1150, 750), fontsize=17)

Label(
    fig[1, 1:2],
    "One gradient-descent step";
    fontsize=25
)

ax3 = Axis3(
    fig[2, 1];
    title="Objective surface",
    xlabel="x₁",
    ylabel="x₂",
    zlabel="f(x)",
    aspect=(1, 1, 0.8)
)

ax2 = Axis(
    fig[2, 2];
    title="Equal-height contours",
    xlabel="x₁",
    ylabel="x₂",
    aspect=DataAspect()
)

# Display the same objective in two ways.
wireframe!(
    ax3, xs, ys, heights;
    color=(:gray, 0.45)
)

contour!(
    ax2, xs, ys, heights;
    levels=[0.5, 2.0, 4.0, 6.5, 10.0, 18.0],
    color=:gray
)

limits!(ax2, -3, 3, -2, 2)

# Create the step-size slider.
controls = SliderGrid(
    fig[3, 1:2],
    (
        label="Step size α",
        range=0.0:0.005:0.30,
        startvalue=0.10,
        format="{:.3f}"
    )
)

# An Observable holds the slider's changing value.
alpha = controls.sliders[1].value

# Recalculate the endpoint whenever alpha changes.
next2 = lift(a -> [point2(next_point(a))], alpha)
next3 = lift(a -> [point3(next_point(a))], alpha)

# Straight step in the two-dimensional variable space.
step2 = lift(alpha) do a
    [point2(x0), point2(next_point(a))]
end

# Samples along ONE search direction, displayed on the surface.
# These are not repeated optimizer iterations.
step3 = lift(alpha) do a
    [
        point3(next_point(t))
        for t in range(0.0, a; length=60)
    ]
end

# Mark the starting point and minimum in 3D.
scatter!(
    ax3, [point3(x0)];
    color=:black,
    marker=:rect,
    markersize=13
)

scatter!(
    ax3, [Point3f(0, 0, 0)];
    color=:black,
    marker=:cross,
    markersize=18
)

# Mark the starting point and minimum on the contour map.
scatter!(
    ax2, [point2(x0)];
    color=:black,
    marker=:rect,
    markersize=13,
    label="Start"
)

scatter!(
    ax2, [Point2f(0, 0)];
    color=:black,
    marker=:cross,
    markersize=18,
    label="Minimum"
)

# Draw the selected step and its endpoint.
lines!(ax3, step3; color=:royalblue, linewidth=4)
scatter!(ax3, next3; color=:royalblue, markersize=15)

lines!(ax2, step2; color=:royalblue, linewidth=3)

scatter!(
    ax2, next2;
    color=:royalblue,
    markersize=15,
    label="Next"
)

# Positive gradient: uphill.
# Scale the arrow only to make it fit the drawing.
arrows2d!(
    ax2,
    [point2(x0)],
    [Vec2f(g0[1], g0[2])];
    lengthscale=0.10,
    color=:darkorange
)

# Update the numerical results when the slider moves.
status = lift(alpha) do a
    v = next_point(a)

    @sprintf(
        "α = %.3f    Next = (%.3f, %.3f)    Objective: %.3f → %.3f",
        a, v[1], v[2], f(x0), f(v)
    )
end

Label(fig[4, 1:2], status)

Legend(
    fig[5, 1:2], ax2;
    orientation=:horizontal,
    framevisible=false
)

Label(
    fig[6, 1:2],
    "Orange arrow: uphill gradient, scaled for display."
)

# Open an interactive native window.
display(GLMakie.Screen(), fig)