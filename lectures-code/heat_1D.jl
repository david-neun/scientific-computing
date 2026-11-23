using LinearAlgebra, Plots, IterativeSolvers

k = 0.02
L = 1.0
n = 100

h = L / (n+1)

#boundries conditions
a = 2.0; b= 2.0

grid = h:h:(L-h)

#initial tem profile
u_0 = @.sin(2*pi*grid)+2

plot(grid,
     u_0,
    label = "u(x, 0) = u_0", 
    xlabel = "x (grid)", 
    ylabel = "u_0", 
    linewidth = 3, 
    title = "Initial Condition u_0 on Spatial Grid"
)

struct HeatOperator
    k::Float64
    h::Float64
    Δt::Float64
    n::Int
end

function LinearAlgebra.mul!(y::AbstractVector{T}, A::HeatOperator, x::AbstractVector{T}) where T
    y .= x
    c = A.Δt * A.k / A.h^2
    
    y[1] += c *( 2*x[1] - x[2]) 

    for i in 2:A.n-1
        y[i] += c * (2*x[i] - x[i+1] - x[i-1])
        
    end
    y[A.n] += c * (2*x[A.n] - x[A.n-1])

    return y
end

Base.size(A::HeatOperator) = (A.n, A.n)
Base.size(A::HeatOperator, dim::Integer) = dim <= 2 ? A.n : 1

#Backward Euler Method, matrix-free CG solver

T = 2.0
Δt = 1e-2
nsteps = ceil(Int, T/Δt)
u = zeros(n, nsteps+1)
u[:,1] .= u_0
# Construct the matrix-free backward-Euler operator.
M = HeatOperator(k, h, Δt, n)

temp = zeros(n)
mul!(temp, M, u_0)
rhs = zeros(n)

for i in 1:nsteps
    #solve Mx = b
    u_i   = @view u[:,i]
    u_ip1 = @view u[:,i+1]
    rhs .= u_i
    rhs[1] += Δt * k * a / h^2
    rhs[end] += Δt * k * b / h^2
    cg!(u_ip1, M, rhs, reltol=1e-6)
end

# plot the solution at different time steps
plot(grid, u[:,1], label = "t = 0", xlabel = "x (grid)", ylabel = "u(x, t)", linewidth = 2, title = "Heat Equation Solution Over Time")
for i in 1:10:nsteps
    plot!(grid, u[:,i], label = "t = $(round(i*Δt, digits=2))")
end
