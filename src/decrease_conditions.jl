"""
    LyapunovDecreaseCondition(check_decrease, rate_metric, strength, rectifier)

Specifies the form of the Lyapunov decrease condition to be used.

# Fields
  - `check_decrease::Bool`: whether or not to train for negativity/nonpositivity of
    ``V̇(x)``.
  - `rate_metric`: should increase with second input, ``V̇(x)``; used when
    `check_decrease == true`.
  - `strength`: specifies the level of strictness for negativity training; should be zero
    when the two inputs are equal and nonnegative otherwise; used when `check_decrease` is
    `true`.
  - `rectifier`: positive when the input is positive and (approximately) zero when
    the input is negative.

# Training conditions

If `check_decrease == true`, training will enforce:

``\\texttt{rate\\_metric}(V(x), V̇(x)) ≤ -\\texttt{strength}(x, x_0).``

The inequality will be approximated by the equation:

``\\texttt{rectifier}(\\texttt{rate\\_metric}(V(x), V̇(x)) + \\texttt{strength}(x, x_0)) = 0.``

Note that the approximate equation and inequality are identical when
``\\texttt{rectifier}(t) = \\max(0, t)``.

If the dynamics truly have a fixed point at ``x_0`` and ``V̇(x)`` is truly the rate of
decrease of ``V(x)`` along the dynamics, then ``V̇(x_0)`` will be ``0`` and there is no need
to train for ``V̇(x_0) = 0``.

# Examples:

Asymptotic decrease can be enforced by requiring
    ``V̇(x) ≤ -C \\lVert x - x_0 \\rVert^2``,
for some positive ``C``, which corresponds to

    rate_metric = (V, dVdt) -> dVdt
    strength = (x, x0) -> C * (x - x0) ⋅ (x - x0)

This can also be accomplished with [`AsymptoticStability`](@ref).

Exponential decrease of rate ``k`` is proven by
    ``V̇(x) ≤ - k V(x)``,
which corresponds to

    rate_metric = (V, dVdt) -> dVdt + k * V
    strength = (x, x0) -> 0.0

This can also be accomplished with [`ExponentialStability`](@ref).

In either case, the rectified linear unit `rectifier = (t) -> max(zero(t), t)` exactly
represents the inequality, but differentiable approximations of this function may be
employed.
"""
struct LyapunovDecreaseCondition{RM, S, R} <: AbstractLyapunovDecreaseCondition
    check_decrease::Bool
    rate_metric::RM
    strength::S
    rectifier::R
end

function Base.show(io::IO, cond::LyapunovDecreaseCondition)
    println(io, "LyapunovDecreaseCondition")

    if cond.check_decrease
        print(io, "    Trains for ")

        try
            @variables x V(..) V̇(..)
            rm = string(cond.rate_metric(V(x), V̇(x)))
            # Replace ^2 with ²
            rm = replace(rm, r"\^2" => "²")
            print(io, "$rm ≤ ")
        catch e
            print(io, "<could not display rate_metric(V(x), V̇(x)): $e> ≤ ")
        end

        try
            @variables x x_0
            str = string(-cond.strength(x, x_0))
            # Replace ^2 with ²
            str = replace(str, r"\^2" => "²")
            println(io, "$str")
        catch e
            println(io, "<could not display strength(x, x_0): $e>")
        end

        try
            @variables a
            rec = string(cond.rectifier(a))
            rec = replace(rec, r"\^2" => "²")
            print(io, "    with approximation a ≤ 0 => $rec ≈ 0")
        catch e
            println(io, "    with approximation a ≤ 0 => <could not display rectifier(a): $e> ≈ 0")
        end
    else
        print(io, "    Does not train for decrease of V along trajectories")
    end
    return
end

function check_decrease(cond::LyapunovDecreaseCondition)::Bool
    return cond.check_decrease
end

function get_decrease_condition(cond::LyapunovDecreaseCondition)
    if cond.check_decrease
        return function (V, dVdt, x, fixed_point)
            _V = V(x)
            _V = _V isa AbstractVector ? _V[] : _V
            _V̇ = dVdt(x)
            _V̇ = _V̇ isa AbstractVector ? _V̇[] : _V̇
            return cond.rectifier(
                cond.rate_metric(_V, _V̇) + cond.strength(x, fixed_point)
            )
        end
    else
        return nothing
    end
end

"""
    StabilityISL(; rectifier)

Construct a [`LyapunovDecreaseCondition`](@ref) corresponding to stability in the sense of
Lyapunov (i.s.L.).

Stability i.s.L. is proven by ``V̇(x) ≤ 0``. The inequality is represented by
``\\texttt{rectifier}(V̇(x)) = 0``. The default value `rectifier = (t) -> max(zero(t), t)`
exactly represents the inequality, but differentiable approximations of this function may be
employed.

# Examples

```jldoctest
julia> StabilityISL()
LyapunovDecreaseCondition
    Trains for V̇(x) ≤ 0
    with approximation a ≤ 0 => max(0, a) ≈ 0

julia> softplus = (t) -> log(one(t) + exp(t));

julia> StabilityISL(rectifier = softplus)
LyapunovDecreaseCondition
    Trains for V̇(x) ≤ 0
    with approximation a ≤ 0 => log(1 + exp(a)) ≈ 0
```
"""
function StabilityISL(; rectifier = (t) -> max(zero(t), t))
    return LyapunovDecreaseCondition(
        true,
        (V, dVdt) -> dVdt,
        (x, x0) -> zero(eltype(x)),
        rectifier
    )
end

"""
    AsymptoticStability(; C, strength, rectifier)

Construct a [`LyapunovDecreaseCondition`](@ref) corresponding to asymptotic stability.

The decrease condition for asymptotic stability is ``V̇(x) < 0``, which is here represented
as ``V̇(x) ≤ - \\texttt{strength}(x, x_0)``, where `strength` is positive definite around
``x_0``. By default, ``\\texttt{strength}(x, x_0) = C \\lVert x - x_0 \\rVert^2`` for the
supplied ``C > 0``. ``C`` defaults to `1e-6`.

The inequality is represented by
``\\texttt{rectifier}(V̇(x) + \\texttt{strength}(x, x_0)) = 0``.
The default value `rectifier = (t) -> max(zero(t), t)` exactly represents the inequality,
but differentiable approximations of this function may be employed.

# Examples

```jldoctest
julia> AsymptoticStability()
LyapunovDecreaseCondition
    Trains for V̇(x) ≤ -1.0e-6((x - x_0)²)
    with approximation a ≤ 0 => max(0, a) ≈ 0

julia> softplus = (t) -> log(one(t) + exp(t));

julia> AsymptoticStability(C = 0.1, rectifier = softplus)
LyapunovDecreaseCondition
    Trains for V̇(x) ≤ -0.1((x - x_0)²)
    with approximation a ≤ 0 => log(1 + exp(a)) ≈ 0
```
"""
function AsymptoticStability(;
        C::Real = 1.0e-6,
        strength = (x, x0) -> C * (x - x0) ⋅ (x - x0),
        rectifier = (t) -> max(zero(t), t)
    )::LyapunovDecreaseCondition
    return LyapunovDecreaseCondition(
        true,
        (V, dVdt) -> dVdt,
        strength,
        rectifier
    )
end

"""
    ExponentialStability(k; rectifier)

Construct a [`LyapunovDecreaseCondition`](@ref) corresponding to exponential stability of
rate ``k``.

The Lyapunov condition for exponential stability is ``V̇(x) ≤ -k V(x)`` for some ``k > 0``.

The inequality is represented by ``\\texttt{rectifier}(V̇(x) + k V(x)) = 0``.
The default value `rectifier = (t) -> max(zero(t), t)` exactly represents the inequality,
but differentiable approximations of this function may be employed.

# Examples

```jldoctest; filter = [r"0?\\.?5V" => "V", r"(?m)\\s*Trains for (V|V̇)\\(x\\) \\+ (V|V̇)\\(x\\) ≤ 0\$"]
julia> ExponentialStability(0.5)
LyapunovDecreaseCondition
    Trains for 0.5V(x) + V̇(x) ≤ 0
    with approximation a ≤ 0 => max(0, a) ≈ 0

julia> softplus = (t) -> log(one(t) + exp(t));

julia> ExponentialStability(5; rectifier = softplus)
LyapunovDecreaseCondition
    Trains for 5V(x) + V̇(x) ≤ 0
    with approximation a ≤ 0 => log(1 + exp(a)) ≈ 0
```
"""
function ExponentialStability(
        k::Real;
        rectifier = (t) -> max(zero(t), t)
    )::LyapunovDecreaseCondition
    return LyapunovDecreaseCondition(
        true,
        (V, dVdt) -> dVdt + k * V,
        (x, x0) -> zero(eltype(x)),
        rectifier
    )
end

# Softplus keeps the searched exponential rate positive. Its argument is clamped at
# `_SOFTPLUS_LINEAR` so `exp` cannot overflow; beyond it the function continues linearly.
# Unlike the `abs`/`max` form, this has derivative 1/2 at 0 under Zygote, and it is
# Symbolics-traceable so the same expression appears in the generated PDESystem.
const _SOFTPLUS_LINEAR = 20
_softplus(t) = log1p(exp(min(t, oftype(t, _SOFTPLUS_LINEAR)))) +
    max(t - oftype(t, _SOFTPLUS_LINEAR), zero(t))

function _inv_softplus(k::Real)
    k > 0 || throw(ArgumentError(lazy"`k0` must be positive, got $k."))
    knee = _softplus(oftype(float(k), _SOFTPLUS_LINEAR))
    return k > knee ? k - knee + _SOFTPLUS_LINEAR : log(expm1(k))
end

"""
    SearchExponentialStability(; k0, weight, rectifier)

Construct a decrease condition that searches for an exponential decay rate during training.

The Lyapunov condition is ``V̇(x) ≤ -k V(x)`` with a trainable ``k > 0``. The rate is
represented as ``k = \\operatorname{softplus}(k')`` so that positivity is enforced while
``k'`` remains unconstrained. [`NeuralLyapunovPDESystem`](@ref) adds ``k'`` as a
`PDESystem` parameter named `k_exp`. Discretize with NeuralPDE's
`PhysicsInformedNN(...; param_estim = true)` so that ``k'`` is optimized together with the
neural-network weights.

Without a reward for large ``k``, training drives the rate toward zero because a smaller
rate makes the decrease inequality easier. Pass
[`search_exponential_stability_loss`](@ref) as NeuralPDE's `additional_loss` to encourage
larger rates. After training, recover ``k`` with [`exponential_stability_rate`](@ref).
The reward competes with the decrease penalty, so the recovered ``k`` is a candidate rate:
check ``V̇(x) + k V(x) ≤ 0`` on a validation grid before relying on it.

When the dynamics have parameters, [`NeuralLyapunovPDESystem`](@ref) substitutes their
numeric values into the generated equations so that NeuralPDE's `param_estim = true`
trains only `k_exp`.

# Keyword Arguments
  - `k0`: initial guess for ``k``. Defaults to `1`.
  - `weight`: coefficient of the additional loss ``-\\texttt{weight} \\, k``. Defaults to
    `1e-4`. Larger values push ``k`` up faster and can violate the decrease inequality;
    start with `1e-5` or smaller if the validation residual is positive.
  - `rectifier`: same role as in [`ExponentialStability`](@ref).

# Examples

```jldoctest
julia> SearchExponentialStability()
SearchExponentialStability
    Initial rate guess k0 = 1.0
    Search weight = 0.0001
LyapunovDecreaseCondition
    Trains for V̇(x) + V(x)*(log1p(exp(min(k_exp, 20))) + max(-20 + k_exp, 0)) ≤ 0
    with approximation a ≤ 0 => max(0, a) ≈ 0
```
"""
struct SearchExponentialStability{R, T <: Real} <: AbstractLyapunovDecreaseCondition
    k0::T
    weight::T
    rectifier::R
    condition::LyapunovDecreaseCondition
end

function SearchExponentialStability(;
        k0::Real = 1.0,
        weight::Real = 1.0e-4,
        rectifier = (t) -> max(zero(t), t)
    )
    k0 > 0 || throw(ArgumentError(lazy"`k0` must be positive, got $k0."))
    weight ≥ 0 || throw(ArgumentError(lazy"`weight` must be nonnegative, got $weight."))
    k_exp = only(@parameters k_exp)
    condition = LyapunovDecreaseCondition(
        true,
        (V, dVdt) -> dVdt + _softplus(k_exp) * V,
        (x, x0) -> zero(eltype(x)),
        rectifier
    )
    T = typeof(float(k0))
    return SearchExponentialStability{typeof(rectifier), T}(
        T(k0), T(weight), rectifier, condition
    )
end

function Base.show(io::IO, cond::SearchExponentialStability)
    println(io, "SearchExponentialStability")
    println(io, "    Initial rate guess k0 = ", cond.k0)
    println(io, "    Search weight = ", cond.weight)
    print(io, cond.condition)
    return
end

check_decrease(cond::SearchExponentialStability)::Bool = check_decrease(cond.condition)

function get_decrease_condition(cond::SearchExponentialStability)
    return get_decrease_condition(cond.condition)
end

"""
    exponential_stability_rate(k_prime)
    exponential_stability_rate(p)

Recover the positive exponential rate ``k = \\operatorname{softplus}(k')`` from the
unconstrained parameter used by [`SearchExponentialStability`](@ref).

If `p` is a vector, the last entry is treated as ``k'``. After NeuralPDE training with
`param_estim = true`, pass `res.u.p`.
"""
exponential_stability_rate(k_prime::Real) = _softplus(k_prime)
exponential_stability_rate(p::AbstractVector) = exponential_stability_rate(p[end])

"""
    search_exponential_stability_loss(cond)

Return a NeuralPDE `additional_loss(phi, θ, p_)` that encourages a large exponential rate
when `cond` is a [`SearchExponentialStability`](@ref) or a
[`RoAAwareDecreaseCondition`](@ref) wrapping one.

The returned function is ``-\\texttt{weight} \\, k`` with
``k = \\operatorname{softplus}(k')`` and ``k'`` taken from the last entry of `p_`.
Use it together with
`PhysicsInformedNN(...; param_estim = true, additional_loss = ...)`.
"""
function search_exponential_stability_loss(cond::SearchExponentialStability)
    weight = cond.weight
    return (phi, θ, p_) -> -weight * exponential_stability_rate(p_)
end

function search_exponential_stability_loss(cond::AbstractLyapunovDecreaseCondition)
    throw(
        ArgumentError(
            lazy"`search_exponential_stability_loss` requires a \
                `SearchExponentialStability` condition, got $(typeof(cond))."
        )
    )
end

"""
    DontCheckDecrease()

Construct a [`LyapunovDecreaseCondition`](@ref) which represents not checking for
decrease of the Lyapunov function along system trajectories. This is appropriate
in cases when the Lyapunov decrease condition has been structurally enforced.
"""
function DontCheckDecrease()::LyapunovDecreaseCondition
    return LyapunovDecreaseCondition(
        false,
        (V, dVdt) -> zero(V),
        (state, fixed_point) -> 0.0,
        (t) -> zero(t)
    )
end
