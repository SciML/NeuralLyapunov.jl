"""
    NeuralLyapunov

Build and train neural Lyapunov-function formulations for dynamical systems.

The package exposes composable structures for the candidate Lyapunov function, its
minimization condition, and its decrease condition. These components are assembled into
symbolic `ModelingToolkitBase.PDESystem`s for use with NeuralPDE. The abstract types and
generic functions documented on the developer API page are extension points for packages
that provide additional formulations.
"""
module NeuralLyapunov

import ChainRulesCore
import DifferentiationInterface
import ForwardDiff
using LinearAlgebra: I, dot, ⋅, checksquare
import Symbolics
using Symbolics: @variables, Equation, Num, diff2term
using ModelingToolkitBase: @named, @parameters, System, PDESystem, parameters, unknowns,
    initial_conditions, operation, unbound_inputs, independent_variables, generate_jacobian,
    generate_control_jacobian
import SciMLBase
using SciMLBase: ODEFunction, ODEInputFunction, ODEProblem, solve, EnsembleProblem,
    EnsembleDistributed, remake
import Base.show
using SymbolicIndexingInterface: SymbolCache, variable_symbols, getp, getsym, ProblemState
using NeuralPDE: PhysicsInformedNN, QuasiRandomTraining, discretize, pinn_metadata, resamples
import NeuralPDE
using OrdinaryDiffEqTsit5: AutoTsit5
using OrdinaryDiffEqRosenbrock: Rosenbrock23
import LuxCore
using LuxCore: AbstractLuxWrapperLayer
using Lux: Chain, Parallel, NoOpLayer, WrappedFunction, f16, f32, f64
using MLDataDevices: CPUDevice, cpu_device, get_device
using StableRNGs: StableRNG
using QuasiMonteCarlo: sample, LatinHypercubeSample
using DataFrames: DataFrame
using MatrixEquations: lyapc, arec
using PrecompileTools: @compile_workload, @setup_workload

const cpud = cpu_device()
const _ad_backend = DifferentiationInterface.AutoForwardDiff()

_forward_derivative(f, x) = DifferentiationInterface.derivative(f, _ad_backend, x)
_forward_gradient(f, x) = DifferentiationInterface.gradient(f, _ad_backend, x)
_forward_jacobian(f, x) = DifferentiationInterface.jacobian(f, _ad_backend, x)

const _single_partial_backend = DifferentiationInterface.AutoForwardDiff(; chunksize = 1)
function _single_partial_jacobian(f, x)
    return DifferentiationInterface.jacobian(f, _single_partial_backend, x)
end

_is_accelerator(device) = !(device === nothing || device isa CPUDevice)

# `device(x)` with the element type of `x`, which device adaptors reduce to `Float32` by default.
function _to_device(device, x::AbstractArray)
    y = device(x)
    return eltype(y) === eltype(x) ? y : copyto!(similar(y, eltype(x)), x)
end
ChainRulesCore.@non_differentiable _to_device(::Any, ::AbstractArray)

struct DefaultJacobian end

# Wide nested duals overflow the GPU shared-memory tiles of GPUArrays' matrix multiply.
function _default_jacobian(phi, θ, outputs)
    return _is_accelerator(get_device(θ)) ? _single_partial_jacobian : _forward_jacobian
end

function _default_jacobian(phi::AbstractVector, θ, outputs)
    on_accelerator = any(something(outputs, eachindex(phi))) do i
        return _is_accelerator(get_device(θ[Symbol(:φ, i)]))
    end
    return on_accelerator ? _single_partial_jacobian : _forward_jacobian
end

include("conditions_specification.jl")
include("structure_specification.jl")
include("minimization_conditions.jl")
include("decrease_conditions.jl")
include("decrease_conditions_RoA_aware.jl")
include("NeuralLyapunovPDESystem.jl")
include("numerical_lyapunov_functions.jl")
include("neuralpde_interface.jl")
include("local_lyapunov.jl")
include("policy_search.jl")
include("logger.jl")
include("benchmark_harness.jl")
include("lux_structures.jl")

# Lyapunov function structures
export NeuralLyapunovStructure, NeuralLyapunovControlStructure, NoAdditionalStructure,
    NonnegativeStructure, PositiveSemiDefiniteStructure, get_numerical_lyapunov_function

# Lux structures
export AdditiveLyapunovNet, MultiplicativeLyapunovNet, VanishAt, SoSPooling,
    StrictlyPositiveSoSPooling

# Minimization conditions
export LyapunovMinimizationCondition, StrictlyPositiveDefinite, PositiveSemiDefinite,
    DontCheckNonnegativity

# Decrease conditions
export LyapunovDecreaseCondition, StabilityISL, AsymptoticStability, ExponentialStability,
    SearchExponentialStability, exponential_stability_rate,
    search_exponential_stability_loss, DontCheckDecrease

# Setting up the PDESystem for NeuralPDE
export NeuralLyapunovSpecification, NeuralLyapunovPDESystem, get_network_and_parameters

# Region of attraction handling
export RoAAwareDecreaseCondition, make_RoA_aware

# Policy search
export add_policy_search, get_policy

# Local Lyapunov analysis
export get_quadratic_lyapunov_function

# Benchmarking tool
export benchmark

@setup_workload begin
    @compile_workload begin
        structure = NonnegativeStructure(1; δ = 0.1)
        spec = NeuralLyapunovSpecification(
            structure,
            DontCheckNonnegativity(),
            AsymptoticStability()
        )
        dynamics = (x, p, t) -> -x
        pde_system = NeuralLyapunovPDESystem(
            dynamics,
            [-1.0, -1.0],
            [1.0, 1.0],
            spec;
            name = :precompile_workload
        )
        phi = (x, θ) -> [sum(x)]
        V, V̇ = get_numerical_lyapunov_function(
            phi,
            nothing,
            structure,
            dynamics,
            [0.0, 0.0]
        )
        V([0.5, -0.5])
        V̇([0.5, -0.5])
        pde_system
    end
end

end
