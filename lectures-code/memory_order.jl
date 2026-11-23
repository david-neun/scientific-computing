# -------------------------------
# This script demonstrates how the order we access and operate on array entries is critical for performance
# Our inner-most loops should traverse memory contiguously.
# Julia (like Fortran, but unlike C/C++) has column-major storage for arrays:

#                                 |1|
# | 1 4 | --- is stored as --->   |2|
# | 2 3 |                         |3|
#                                 |4|

# ...therefore our inner-most loops should move down a single column (or traverse rows fastest)
# This concept is demonstrated for matrix-vector multiplication below.
# ------------------------------------------

# -----------------
# Imports

using BenchmarkTools

# -------------
# Functions

function matvecmult_bad(A::Matrix{T}, x::Vector{T}) where T
    n,m = size(A)
    @assert m == length(x) # Dimension check
    b = zeros(T, n) # Allocate result of the same element type
    # Bad loop below
    # Traverses columns fastest: Most of each cache line is wasted
    # Most of the runtime is spent moving memory RAM -> cache
    for i in 1:n
        for j in 1:m
            b[i] += A[i,j] * x[j] 
        end
    end
    return b
end

function matvecmult_good(A::Matrix{T}, x::Vector{T}) where T
    n,m = size(A)
    @assert m == length(x) # Dimension check
    b = zeros(T, n) # Allocate result of the same element type
    # Good loop below
    # Traverses rows fastest: Most of each cache line is used.
    # Most of the time is spent on FLOPs (Yay!)
    for j in 1:m
        xj = x[j]
        for i in 1:n
            b[i] += A[i,j] * xj
        end
    end
    return b
end

# -------------------------
# Generate test quantities

n = 3_000;
m = 3_000;

A = randn(n, m);
x = randn(m);

# ------------------------
# Benchmark

@btime matvecmult_bad($A, $x);
@btime matvecmult_good($A, $x);