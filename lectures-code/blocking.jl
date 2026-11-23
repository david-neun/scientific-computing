# -------------------------------------
# A demonstration of blocking (or tiling) for matrix-matrix multiplication
# Matrices are partitioned into b x b submatrices to enable cache reuse
# and reduce the number of times a matrix entry needs to be moved RAM <-> Cache.
# We aim to tune the block sizes so that all submatrices required for a suboperation
# just barely fit into cache. For a single block partition, aim for your L2 cache size.
# Run `lscpu --cache` in your terminal to see your cache sizes. Note that L2 and L1 are per-core, and you
# should aim for the per-core size (`ONE-SIZE` in the `lscpu`), not the total pooled memory.
# ------------------------------------

# Good loop order, but no blocking. For large matrices,
# matrix `A` will need to be read into cache size(C,2) times.
function matmatmult!(C::Matrix{T}, A::Matrix{T}, B::Matrix{T}) where T
    n,m = size(A)
    m_,p = size(B)
    @assert m == m_ # Ensure inner dims match
    @assert (n,p) == size(C) # Ensure outer dims match
    fill!(C, zero(T))
    @inbounds for k in 1:p
        for j in 1:m
            bjk = B[j,k]
            @simd for i in 1:n
                C[i,k] += A[i,j] * bjk
            end
        end
    end
    return C
end

# Same as above, but `C` is not filled with zeros.
# Required as a subroutine for the blocked multiplication below.
function _matmatmult!(C, A, B)
    n,m = size(A)
    m_,p = size(B)
    @assert m == m_ # Ensure inner dims match
    @assert (n,p) == size(C) # Ensure outer dims match
    @inbounds for k in 1:p
        for j in 1:m
            bjk = B[j,k]
            @simd for i in 1:n
                C[i,k] += A[i,j] * bjk
            end
        end
    end
    return C
end

# A blocked version with `bs` x `bs` submatrices.
function matmatmult_blocked!(C::Matrix{T}, A::Matrix{T}, B::Matrix{T}; bs::Int = 256) where T
    n,m = size(A)
    m_,p = size(B)
    @assert m == m_ # Ensure inner dims match
    @assert (n,p) == size(C) # Ensure outer dims match
    fill!(C, zero(T))
    @inbounds for k in 1:bs:p
        k_stop = min(p, k+bs-1)
        for j in 1:bs:m
            j_stop = min(m, j+bs-1)
            Bjk = @view B[j:j_stop,k:k_stop]
            for i in 1:bs:n
                i_stop = min(n, i+bs-1)
                Aij = @view A[i:i_stop,j:j_stop]
                Cik = @view C[i:i_stop,k:k_stop]
                _matmatmult!(Cik, Aij, Bjk)
            end
        end
    end
    return C
end

# ----------------

n = 3_000
m = 3_000
p = 3_000

T = Float64

A = randn(T, n,m)
B = randn(T, m,p)
C = zeros(T, n, p)

matmatmult!(C, A, B)
matmatmult_blocked!(C, A, B)

@time matmatmult!(C, A, B);
@time matmatmult_blocked!(C, A, B; bs = 256);

