# Lyapunov Decrease Condition

To represent the condition that the Lyapunov function ``V(x)`` must decrease along system trajectories, we typically introduce a new function ``\dot{V}(x) = \nabla V(x) \cdot f(x)``.
This function represents the rate of change of ``V`` along system trajectories.
That is to say, if ``x(t)`` is a trajectory defined by ``\frac{dx}{dt} = f(x)``, then ``\dot{V}(x(t)) = \frac{d}{dt} [ V(x(t)) ]``.
It is then sufficient to show that ``\dot{V}(x)`` is negative away from the fixed point and zero at the fixed point, since a negative derivative means a decreasing function.

Put mathematically, it is sufficient to require ``\dot{V}(x) < 0 \, \forall x \ne x_0`` and ``\dot{V}(x_0) = 0``.
We call such functions negative definite (around the fixed point ``x_0``).
The weaker condition that ``\dot{V}(x) \le 0 \, \forall x \ne x_0`` and ``\dot{V}(x_0) = 0`` is negative *semi-*definiteness.

The condition that ``\dot{V}(x_0) = 0`` is satisfied by the definition of ``\dot{V}`` and the fact that ``x_0`` is a fixed point, so we do not need to train for it.
In cases where the dynamics have some dependence on the neural network (e.g., in [policy search](policy_search.md)), we should rather train directly for ``f(x_0) = 0``, since the minimization condition will also guarantee ``[\nabla V](x_0) = 0``, so ``\dot{V}(x_0) = 0``.

NeuralLyapunov.jl provides the [`LyapunovDecreaseCondition`](@ref) struct for users to specify the form of the decrease condition to enforce through training.

```@docs
LyapunovDecreaseCondition
```

## Pre-defined decrease conditions

```@docs
AsymptoticStability
ExponentialStability
SearchExponentialStability
exponential_stability_rate
search_exponential_stability_loss
StabilityISL
DontCheckDecrease
```

## Searching for an exponential rate

[`ExponentialStability`](@ref) needs a decay rate ``k > 0`` in advance. When that rate is
unknown, use [`SearchExponentialStability`](@ref) instead. The generated `PDESystem` then
contains a trainable parameter `k_exp`, and the decrease condition uses
``k = \operatorname{softplus}(k_{\mathrm{exp}})``.

Discretize with NeuralPDE using `param_estim = true` so that `k_exp` is optimized with the
network weights, and pass [`search_exponential_stability_loss`](@ref) as `additional_loss`
so training is rewarded for larger rates. After solving, convert the trained parameter with
[`exponential_stability_rate`](@ref). The `weight` keyword controls how strongly large rates
are preferred. The reward competes with the decrease penalty, so the trained rate is a
candidate, not a certificate: evaluate ``V̇(x) + k V(x)`` on a validation grid and, if it is
positive, lower the weight or retrain with [`ExponentialStability`](@ref) at a candidate
rate.

```julia
decrease_condition = SearchExponentialStability(; k0 = 0.2, weight = 1.0e-4)
spec = NeuralLyapunovSpecification(structure, minimization_condition, decrease_condition)
@named pde_system = NeuralLyapunovPDESystem(dynamics, lb, ub, spec; p)
discretization = PhysicsInformedNN(
    chain,
    strategy;
    param_estim = true,
    additional_loss = search_exponential_stability_loss(decrease_condition),
)
prob = discretize(pde_system, discretization)
res = Optimization.solve(prob, Adam(); maxiters = 500)
k = exponential_stability_rate(res.u.p)
```


## Defining your own decrease condition

```@meta
CurrentModule = NeuralLyapunov
```

If a user wishes to define their own version of the decrease condition in a form other than
``\texttt{rate\_metric}(V(x), \dot{V}(x)) \le - \texttt{strength}(x, x_0)``,
they must define their own subtype of [`AbstractLyapunovDecreaseCondition`](@ref).

```@docs
AbstractLyapunovDecreaseCondition
```

When constructing the PDESystem, [`NeuralLyapunovPDESystem`](@ref) uses [`check_decrease`](@ref) to determine if it should include an equation equating the result of [`get_decrease_condition`](@ref) to zero.

```@docs
check_decrease
get_decrease_condition
```
