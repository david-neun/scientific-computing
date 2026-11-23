# ---------------------
# ---------------------
# Demonstration of an LU factorization and solver for banded matrices
# ---------------------
# ---------------------

# imports
using LinearAlgebra
using Random

# ---------------------
# Structs and functions
# ---------------------

# Non-zero bands are stored as rows in `AB``, while `k1` and `k2` provide the lower and uppper bandwidth.
# The methods lower down assume that the zero-pad is leading for the first k2 rows (the upper bands)
# and trailing for the last k1 rows (the lower bands).
struct BandedMatrix{T}
    AB :: Matrix{T}
    k1 :: Int
    k2 :: Int
end

# Literally identical to the above, but named so that the solve method `\` knows the matrix is already factorized.
struct BandedLU{T}
    AB :: Matrix{T}
    k1 :: Int
    k2 :: Int
end

# Constructs a banded matrix from a vector of band vectors. 
# Assumes the band vectors are ordered top-bottom, with the upper bands, diagonal band, and then lower bands.
function BandedMatrix(bands::Vector{Vector{T}}) where T
    nbands = length(bands)
    ℓ = length.(bands)
    n, d = findmax(ℓ)
    k2 = d - 1
    k1 = nbands - d
    AB = zeros(T, nbands, n)
    for r in 1:k2
        pad = (k2 - r + 1)
        @assert length(bands[r]) == n - pad
        AB[r,(pad+1):n] .= bands[r]
    end
    AB[d,:] .= bands[d]
    for r in (d+1):(d+k1)
        pad = r - d
        @assert length(bands[r]) == n - pad
        AB[r, 1:(n-pad)] .= bands[r]
    end
    BandedMatrix(AB, k1, k2)
end

# Method to cast a BandedMatrix to a dense Matrix.
# Only used to compare the banded solves to a naive LU.
function Base.Matrix(A::BandedMatrix{T}) where T
    AB = A.AB
    n = size(AB,2)
    k1 = A.k1
    k2 = A.k2
    d = k2 + 1
    M = zeros(T, n, n)
    for j in 1:n
        for i in max(1, j - k2):min(n, j + k1)
            M[i, j] = AB[d+i-j, j]
        end
    end
    M
end

# Banded LU decompisition. Identical to a regular LU, but loops stop at the bandwidth.
function LinearAlgebra.lu(A::BandedMatrix)
    AB = float.(A.AB)
    n = size(AB,2)
    k1 = A.k1
    k2 = A.k2
    d = k2 + 1
    @inbounds for j in 1:n-1
        m = min(k1, n - j)
        invp = inv(AB[d, j])
        for r in 1:m                      
            AB[d+r, j] *= invp
        end
        for c in 1:min(k2, n - j)         
            u = AB[d-c, j+c]             
            iszero(u) && continue
            @simd for r in 1:m            
                AB[d-c+r, j+c] -= AB[d+r, j] * u
            end
        end
    end
    BandedLU(AB, k1, k2)
end

# Forward/backward solve with a BandedLU
function Base.:\(F::BandedLU, b::AbstractVector)
    AB = F.AB
    n = size(AB,2)
    @assert n == length(b)
    k1 = F.k1
    k2 = F.k2
    d = k2 + 1
    x = copyto!(similar(b, promote_type(eltype(AB), eltype(b))), b)
    @inbounds for j in 1:n-1              
        xj = x[j]
        for r in 1:min(k1, n - j)
            x[j+r] -= AB[d+r, j] * xj
        end
    end
    @inbounds for j in n:-1:1             
        x[j] /= AB[d, j]
        xj = x[j]
        for c in 1:min(k2, j - 1)
            x[j-c] -= AB[d-c, j] * xj     
        end
    end
    x
end

# -----------------------
# Test
# -----------------------

# Generate a banded matrix

n = 5_000
k1 = 1
k2 = 1

bands = Vector{Vector{Float64}}(undef, k1+k2+1)

Random.seed!(96)
for r in 1:k2
    pad = (k2 - r + 1)
    bands[r] = rand(n - pad)
end
d = k2 + 1
bands[d] = 2 .+ rand(n)
for r in (d+1):(d+k1)
    pad = r - d
    bands[r] = rand(n-pad)
end

A = BandedMatrix(bands)

# Perform an lu 

A_lu = lu(A)
@time lu(A);

Am = Matrix(A);
Am_lu = lu(Am);
@time lu(Am);

# Solve a system

b = randn(n);

x_hat = A_lu \ b;
@time A_lu \ b;

x_hat2 = Am_lu \ b;
@time Am_lu \ b;