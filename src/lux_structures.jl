# Enzyme on Julia 1.10 rejects numbers or arrays held by a layer, so `isbits` coordinates are
# stored in the type of `ref`.
"""
    VanishAt(model, x0)

Lux layer computing `model(x) - model(x0)`, which is exactly zero at `x0` when `x0` is
evaluated on its own. In a batch of several states, `model` may round differently, so the
value at `x0` can differ from zero by rounding error.

Use it for a network that must vanish at the fixed point, such as a controller that should
apply no input at the equilibrium. `x0` is converted to the precision of `x`; the output has
the precision that `model` gives for `x`. The layer adds no Lux layer state, as required by
`NeuralPDE.PhysicsInformedNN`.

# Arguments
  - `model`: the Lux layer to evaluate; it must be stateless.
  - `x0`: a vector or tuple with the length of the input of `model`.
"""
struct VanishAt{M, R} <: AbstractLuxWrapperLayer{:model}
    model::M
    ref::R

    VanishAt(model::M, ref::Val) where {M} = new{M, typeof(ref)}(model, ref)
    function VanishAt(model::M, x0::Tuple) where {M}
        ref = isbits(x0) ? Val(x0) : x0
        return new{M, typeof(ref)}(model, ref)
    end
end
VanishAt(model, x0::AbstractVector) = VanishAt(model, Tuple(x0))

_coordinates(::Val{x0}) where {x0} = x0
_coordinates(x0::Tuple) = x0

# `x0` as a one-column matrix with the precision and device of `x`
function _reference_column(x, ref)
    x0 = collect(map(Base.Fix1(convert, float(eltype(x))), _coordinates(ref)))
    return copyto!(similar(x, eltype(x0), (length(x0), 1)), x0)
end
ChainRulesCore.@non_differentiable _reference_column(::Any, ::Any)

# Integer states in the precision `model` computes in, so that `x` and `x0` take the same path
_float_states(model, x, ps, st) = x
function _float_states(model, x::AbstractMatrix{<:Integer}, ps, st)
    return float(eltype(first(model(x, ps, st)))).(x)
end

function (s::VanishAt)(x::AbstractMatrix, ps, st)
    x = _float_states(s.model, x, ps, st)
    ϕx, st = s.model(x, ps, st)
    ϕ0, st = s.model(_reference_column(x, s.ref), ps, st)
    return ϕx .- ϕ0, st
end

function (s::VanishAt)(x::AbstractVector, ps, st)
    y, st = s(reshape(x, :, 1), ps, st)
    return vec(y), st
end

function _fixed_point(; dim_m = nothing, fixed_point = nothing)
    fixed_point === nothing || return fixed_point
    dim_m === nothing &&
        throw(ArgumentError("Either `dim_m` or `fixed_point` must be provided."))
    return zeros(dim_m)
end

"""
    AdditiveLyapunovNet(ϕ; ψ, m, r, dim_ϕ, dim_m, fixed_point)

Construct a Lyapunov-Net with the following structure:
```math
    V(x) = ψ(ϕ(x) - ϕ(x_0)) + r(m(x) - m(x_0)),
```
where ``x_0`` is `fixed_point` and the functions are defined as below.
If the functions meet the conditions listed below, the resulting model will be positive
definite (around `fixed_point`), as the ``r`` term will be positive definite and the ``ψ``
term will be positive semidefinite.

# Arguments
  - `ϕ`: The base neural network model.
  - `ψ`: A Lux layer representing a positive semidefinite function that maps the output of
    `ϕ` to a scalar value; defaults to [`SoSPooling()`](@ref) (i.e.,
    ``\\lVert ⋅ \\rVert^2``). Users may provide a function instead of a Lux layer, in which
    case it will be wrapped into a layer via
    [`Lux.WrappedFunction`](https://lux.csail.mit.edu/dev/api/Lux/layers#Misc.-Helper-Layers).
  - `m`: Optional pre-processing layer for use before `r`. This layer should output a vector
    of dimension `dim_m` and ``m(x) = m(x_0)`` should imply that ``x`` is an equilibrium to
    be analyzed by the Lyapunov function. Defaults to
    [`Lux.NoOpLayer()`](https://lux.csail.mit.edu/dev/api/Lux/layers#Misc.-Helper-Layers),
    which is typically the right choice when analyzing a single equilibrium point. If any of
    the state variables are periodic, consider a function computing their sine and cosine.
    Users may provide a function instead of a
    Lux layer, in which case it will be wrapped into a layer via
    [`Lux.WrappedFunction`](https://lux.csail.mit.edu/dev/api/Lux/layers#Misc.-Helper-Layers).
  - `r`: A Lux layer representing a positive definite function that maps the output of `m`
    to a scalar value; defaults to [`SoSPooling()`](@ref) (i.e., ``\\lVert ⋅ \\rVert^2``).
    Users may provide a function instead of a Lux layer, in which case it will be wrapped
    into a layer via
    [`Lux.WrappedFunction`](https://lux.csail.mit.edu/dev/api/Lux/layers#Misc.-Helper-Layers).
  - `dim_ϕ`: Optional dimension of the output of `ϕ`, which is determined by `ϕ` itself. It
    documents the call and has no effect on the model.
  - `dim_m`: The dimension of the output of `m`, used only for the default `fixed_point`.
    Users must provide at least one of `dim_m` and `fixed_point`.
  - `fixed_point`: The fixed point, as a vector in the input space of `ϕ` and `m`; defaults
    to `zeros(dim_m)`, which requires that `m` preserves the dimension of its input.
"""
function AdditiveLyapunovNet(
        ϕ;
        ψ = SoSPooling(),
        m = NoOpLayer(),
        r = SoSPooling(),
        dim_ϕ = nothing,
        kwargs...
    )
    fixed_point = _fixed_point(; kwargs...)

    if ψ isa Function
        ψ = WrappedFunction(ψ)
    end
    if m isa Function
        m = WrappedFunction(m)
    end
    if r isa Function
        r = WrappedFunction(r)
    end

    return Parallel(
        +,
        Chain(
            VanishAt(ϕ, fixed_point),
            ψ
        ),
        Chain(
            VanishAt(m, fixed_point),
            r
        )
    )
end

"""
    MultiplicativeLyapunovNet(ϕ; ζ, m, r, dim_m, fixed_point)
Construct a Lyapunov-Net with the following structure:
```math
    V(x) = ζ(ϕ(x)) (r(m(x) - m(x_0))),
```
where ``x_0`` is `fixed_point` and the functions are defined as below.
If the functions meet the conditions listed below, the resulting model will be positive
definite (around `fixed_point`), as the ``r`` term will be positive definite and the ``ζ``
term will be strictly positive.

# Arguments
  - `ϕ`: The base neural network model.
  - `ζ`: A Lux layer representing a strictly positive function that maps the output of
    `ϕ` to a scalar value; defaults to [`StrictlyPositiveSoSPooling()`](@ref) (i.e.,
    ``1 + \\lVert ⋅ \\rVert^2``). Users may provide a function instead of a Lux layer, in
    which case it will be wrapped into a layer via
    [`Lux.WrappedFunction`](https://lux.csail.mit.edu/dev/api/Lux/layers#Misc.-Helper-Layers).
  - `m`: Optional pre-processing layer for use before `r`. This layer should output a vector
    of dimension `dim_m` and ``m(x) = m(x_0)`` should imply that ``x`` is an equilibrium to
    be analyzed by the Lyapunov function. Defaults to
    [`Lux.NoOpLayer()`](https://lux.csail.mit.edu/dev/api/Lux/layers#Misc.-Helper-Layers),
    which is typically the right choice when analyzing a single equilibrium point. If any of
    the state variables are periodic, consider a function computing their sine and cosine.
    Users may provide a function instead of a
    Lux layer, in which case it will be wrapped into a layer via
    [`Lux.WrappedFunction`](https://lux.csail.mit.edu/dev/api/Lux/layers#Misc.-Helper-Layers).
  - `r`: A Lux layer representing a positive definite function that maps the output of `m`
    to a scalar value; defaults to [`SoSPooling()`](@ref) (i.e., ``\\lVert ⋅ \\rVert^2``).
    Users may provide a function instead of a Lux layer, in which case it will be wrapped
    into a layer via
    [`Lux.WrappedFunction`](https://lux.csail.mit.edu/dev/api/Lux/layers#Misc.-Helper-Layers).
  - `dim_m`: The dimension of the output of `m`, used only for the default `fixed_point`.
    Users must provide at least one of `dim_m` and `fixed_point`.
  - `fixed_point`: The fixed point, as a vector in the input space of `ϕ` and `m`; defaults
    to `zeros(dim_m)`, which requires that `m` preserves the dimension of its input.
"""
function MultiplicativeLyapunovNet(
        ϕ;
        ζ = StrictlyPositiveSoSPooling(),
        m = NoOpLayer(),
        r = SoSPooling(),
        kwargs...
    )
    fixed_point = _fixed_point(; kwargs...)

    if ζ isa Function
        ζ = WrappedFunction(ζ)
    end
    if m isa Function
        m = WrappedFunction(m)
    end
    if r isa Function
        r = WrappedFunction(r)
    end

    return Parallel(
        .*,
        Chain(ϕ, ζ),
        Chain(
            VanishAt(m, fixed_point),
            r
        )
    )
end

"""
    SoSPooling(; dim = 1)

Construct a pooling function that computes the sum of squares along the dimension `dim`.
"""
SoSPooling(; dim = 1) = WrappedFunction(x -> sum(abs2, x, dims = dim))

"""
    StrictlyPositiveSoSPooling(; dim = 1)

Construct a pooling function that computes 1 + the sum of squares along the dimension `dim`.
"""
function StrictlyPositiveSoSPooling(; dim = 1)
    return WrappedFunction(x -> one(eltype(x)) .+ sum(abs2, x, dims = dim))
end
