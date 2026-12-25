using NeuralPDE, Lux, NeuralLyapunov
using ModelingToolkitBase: @named
using StableRNGs
using Test

println("Untraced dynamics")

function linear_dynamics(x, p, t)
    return -x
end

# Same linear map, written so Symbolics cannot trace it.
function untraceable_linear_dynamics(x, p, t)
    xf = Float64.(x)
    return -xf
end

function open_loop_dynamics(x, u, p, t)
    return [x[2], -x[1] + u[1]]
end

function untraceable_open_loop_dynamics(x, u, p, t)
    xf = Float64.(x)
    uf = Float64.(u)
    return [xf[2], -xf[1] + uf[1]]
end

lb = [-1.0, -1.0]
ub = [1.0, 1.0]
structure = NonnegativeStructure(1; δ = 0.1)
spec = NeuralLyapunovSpecification(structure, DontCheckNonnegativity(), AsymptoticStability())

@testset "Default construction still traces dynamics" begin
    @test_throws MethodError NeuralLyapunovPDESystem(
        untraceable_linear_dynamics, lb, ub, spec; name = :traced_untraceable
    )
end

@testset "Registered dynamics construct a PDESystem" begin
    @named pde = NeuralLyapunovPDESystem(
        untraceable_linear_dynamics, lb, ub, spec; trace_dynamics = false
    )
    @test !isempty(pde.eqs)
end

rng = StableRNG(0)
chain = Lux.Chain(Lux.Dense(2, 8, tanh), Lux.Dense(8, 1))
ps, st = Lux.setup(rng, chain)
strategy = NeuralPDE.GridTraining(1.0)
discretization = PhysicsInformedNN(chain, strategy; init_params = ps, init_states = st)

function problem_loss(pde, discretization)
    prob = discretize(pde, discretization)
    return prob.f(prob.u0, prob.p), prob.u0
end

@testset "Registered linear dynamics match traced loss" begin
    @named pde_traced = NeuralLyapunovPDESystem(linear_dynamics, lb, ub, spec)
    @named pde_registered = NeuralLyapunovPDESystem(
        linear_dynamics, lb, ub, spec; trace_dynamics = false
    )
    @named pde_untraceable = NeuralLyapunovPDESystem(
        untraceable_linear_dynamics, lb, ub, spec; trace_dynamics = false
    )

    loss_traced, θ = problem_loss(pde_traced, discretization)
    prob_registered = discretize(pde_registered, discretization)
    prob_untraceable = discretize(pde_untraceable, discretization)

    @test prob_registered.f(θ, prob_registered.p) ≈ loss_traced
    @test isfinite(prob_untraceable.f(θ, prob_untraceable.p))
end

@testset "Registered policy-search dynamics match traced loss" begin
    control_structure = add_policy_search(structure, 1)
    control_spec = NeuralLyapunovSpecification(
        control_structure, DontCheckNonnegativity(), AsymptoticStability()
    )
    chains = [Lux.Chain(Lux.Dense(2, 6, tanh), Lux.Dense(6, 1)) for _ in 1:2]
    control_ps = [Lux.setup(rng, c)[1] for c in chains]
    control_disc = PhysicsInformedNN(chains, strategy; init_params = control_ps)

    @named pde_traced = NeuralLyapunovPDESystem(open_loop_dynamics, lb, ub, control_spec)
    @named pde_registered = NeuralLyapunovPDESystem(
        open_loop_dynamics, lb, ub, control_spec; trace_dynamics = false
    )
    @named pde_untraceable = NeuralLyapunovPDESystem(
        untraceable_open_loop_dynamics, lb, ub, control_spec; trace_dynamics = false
    )

    θ = discretize(pde_traced, control_disc).u0
    function pde_loss(pde, disc, θ)
        sym = NeuralPDE.symbolic_discretize(pde, disc)
        return sym.loss_functions.pde_loss_functions[1](θ)
    end

    loss_traced = pde_loss(pde_traced, control_disc, θ)
    @test pde_loss(pde_registered, control_disc, θ) ≈ loss_traced
    @test isfinite(pde_loss(pde_untraceable, control_disc, θ))
end
