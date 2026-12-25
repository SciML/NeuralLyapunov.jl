# Solving a Neural Lyapunov Problem

NeuralLyapunov.jl represents neural Lyapunov problems as systems of partial differential equations, using the `ModelingToolkit.PDESystem` type.
Such a `PDESystem` can then be solved using a physics-informed neural network through [NeuralPDE.jl](https://github.com/SciML/NeuralPDE.jl).

Candidate Lyapunov functions will be trained within a box domain subset of the state space.

```@docs
NeuralLyapunovPDESystem
```

## Matching a reference Lyapunov function or policy

`NeuralLyapunovPDESystem` can add loss terms that pull the candidate Lyapunov function
and/or control policy toward a reference near the equilibrium. Pass `V_ref` and/or
`policy_ref`, each callable as a function of the state. The constructed `PDESystem` then
includes

```math
w(x)\bigl(V(x) - V_{\mathrm{ref}}(x)\bigr) = 0
```

and/or

```math
w(x)\bigl(\pi(x) - \pi_{\mathrm{ref}}(x)\bigr) = 0.
```

The default weight equals 1 at the equilibrium and decays toward the boundary of the
training domain. Supply `reference_weight` to use a different `w(x)`. A typical choice of
`V_ref` is the quadratic Lyapunov function of the linearized dynamics from
[`get_quadratic_lyapunov_function`](@ref). Policy matching requires a neural controller,
constructed with [`add_policy_search`](@ref).

!!! warning


    When using [`NeuralLyapunovPDESystem`](@ref), the Lyapuonv function structure, minimization and decrease conditions, and dynamics will all be symbolically traced to generate the resulting `PDESystem` equations.
    In some cases tracing results in more efficient code, but in others it can result in inefficiencies or even errors.
    
    If the generated `PDESystem` is then used with NeuralPDE.jl, that library's parser will convert the equations into Julia functions representing the loss, which presents another opportunity for unexpected errors.

## Extracting the numerical Lyapunov function

We provide the following convenience function for generating the Lyapunov function after the parameters have been found.
If the `PDESystem` was solved using NeuralPDE.jl and Optimization.jl, then the argument `phi` is a field of the output of `NeuralPDE.discretize` and the argument `θ` is `res.u.depvar` where `res` is the result of the optimization.

```@docs
get_numerical_lyapunov_function
```
