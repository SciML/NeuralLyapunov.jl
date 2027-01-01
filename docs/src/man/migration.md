# Migrating from NeuralLyapunov 0.4

NeuralLyapunov 0.5 uses NeuralPDE 7. These changes affect existing code.

## Networks

`PhysicsInformedNN` does not support Lux layer state, so every layer must be stateless.
Drop `init_states`, and replace `Boltz.Layers.PeriodicEmbedding` with a `Lux.WrappedFunction` that computes the sine and cosine of periodic states, as in the [policy search demo](../demos/policy_search.md).
For a controller that must be zero at the fixed point, use [`VanishAt`](@ref) instead of `Boltz.Layers.ShiftTo`.

Every network in a vector of networks needs trainable parameters.
Combine a network without parameters with a trained one in a single network, e.g., with `Lux.Parallel(vcat, ...)`.

## Trained networks

Get the networks and their parameters from the optimization problem and its solution with [`get_network_and_parameters`](@ref), instead of reading `discretization.phi` and `res.u`:

```julia
prob = discretize(pde_system, discretization)
res = solve(prob, opt; maxiters = 300, wrap = Val(false))
phi, θ = get_network_and_parameters(prob, res)
V, V̇ = get_numerical_lyapunov_function(phi, θ, structure, f, fixed_point)
```

`phi` is a vector with one function per network output, and `θ` is a `NamedTuple` with one flat parameter vector per output.
`benchmark` returns `phi` and `θ` in the same form.

## Initial parameters

`init_params` of a vector of networks is a vector with one entry per network.
`benchmark` also takes the `θ` it returns and a `ComponentArray` saved from NeuralLyapunov 0.4, with entries `φ1`, `φ2`, ....

## Training

NeuralPDE redraws collocation points between Optimisers.jl steps for strategies that resample, both in `benchmark` and when calling `solve` directly.
For a fixed batch when calling `solve` directly, set `resampling = false` on `PhysicsInformedNN`.
Optimizers that need deterministic objective evaluations use fixed points automatically.
`QuasiRandomTraining(...; resampling = false, minibatch = n)` trains on one fixed set of points, and `QuadratureTraining` needs a fixed-node rule such as `Integrals.GaussLegendre`.

`benchmark` logs losses at the optimizer's own iteration numbers, continued across optimization passes.
Optimizers without callback support train without logging losses.
