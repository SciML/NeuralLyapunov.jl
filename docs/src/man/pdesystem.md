# Solving a Neural Lyapunov Problem

NeuralLyapunov.jl represents neural Lyapunov problems as systems of partial differential equations, using the `ModelingToolkit.PDESystem` type.
Such a `PDESystem` can then be solved using a physics-informed neural network through [NeuralPDE.jl](https://github.com/SciML/NeuralPDE.jl).

Candidate Lyapunov functions will be trained within a box domain subset of the state space.

```@docs
NeuralLyapunovPDESystem
```

!!! warning

    When using [`NeuralLyapunovPDESystem`](@ref), the Lyapuonv function structure, minimization and decrease conditions, and dynamics will all be symbolically traced to generate the resulting `PDESystem` equations.
    In some cases tracing results in more efficient code, but in others it can result in inefficiencies or even errors.
    
    If the generated `PDESystem` is then used with NeuralPDE.jl, that library's parser will convert the equations into Julia functions representing the loss, which presents another opportunity for unexpected errors.

!!! warning "Use one floating-point precision"

    Give the system parameters `p` the same precision as the network parameters, which Lux initializes as `Float32`.
    Training a `Float32` network with `Float64` parameters uses both precisions in one loss, which Enzyme, the default differentiation backend, may be unable to differentiate.
    [`benchmark`](@ref) converts the parameters itself.

## Training on a GPU

[`benchmark`](@ref) trains on the GPU when `init_params` is stored there.
To train without it, call `NeuralPDE.discretize` with the parameters on the CPU and `AutoZygote()`, then move the network parameters and the collocation points to the GPU:

```julia
using NeuralPDE, Lux, LuxCUDA, SymbolicIndexingInterface
using ADTypes: AutoZygote
using OptimizationOptimisers: Adam
using SciMLBase: remake

prob = discretize(pde_system, PhysicsInformedNN(chain, strategy; init_params = ps); adtype = AutoZygote())

gpud = CUDADevice()
blocks = pinn_metadata(prob).blocks
data = [
    sym => gpud(getp(prob, sym)(prob))
    for block in blocks for sym in (block.xs, block.w) if sym !== nothing
]
prob = remake(prob; u0 = gpud(prob.u0), p = isempty(data) ? prob.p : data)

# Draw new collocation points at every iteration
resample = (state, loss) -> (resample!(state.p, pinn_metadata(prob)); false)
res = solve(prob, Adam(1.0f-2); maxiters = 500, callback = resample, wrap = Val(false))
phi, θ = get_network_and_parameters(prob, res)
```

Use `Float32` network parameters, system parameters, and bounds, since `gpud` converts `Float64` arrays to `Float32`.

## Extracting the numerical Lyapunov function

We provide the following convenience function for generating the Lyapunov function after the parameters have been found.
If the `PDESystem` was solved using NeuralPDE.jl and Optimization.jl, then the arguments `phi` and `θ` are returned by [`get_network_and_parameters`](@ref), called with the `OptimizationProblem` returned by `NeuralPDE.discretize` and the result of the optimization.

```@docs
get_network_and_parameters
get_numerical_lyapunov_function
```
