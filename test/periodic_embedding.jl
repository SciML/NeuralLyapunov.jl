# Stateless embedding of a pendulum state (θ, ω) that is 2π-periodic in θ
periodic_embedding(x::AbstractMatrix) = vcat(x[2:2, :], sin.(x[1:1, :]), cos.(x[1:1, :]))
periodic_embedding(x::AbstractVector) = vec(periodic_embedding(reshape(x, :, 1)))
