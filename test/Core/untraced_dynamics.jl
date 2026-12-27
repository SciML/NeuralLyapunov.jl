using NeuralPDE, Lux, NeuralLyapunov
using ModelingToolkitBase: @named, @parameters, System, mtkcompile, unknowns, t_nounits, D_nounits
using SciMLBase: ODEFunction, ODEInputFunction
using Symbolics: @variables
import ForwardDiff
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

@testset "Registered dynamics preserve empty parameter vectors" begin
    dynamics(x, p, t) = -(1 + length(p)) .* x
    @named traced = NeuralLyapunovPDESystem(dynamics, lb, ub, spec; p = Float64[])
    @named registered = NeuralLyapunovPDESystem(
        dynamics, lb, ub, spec; p = Float64[], trace_dynamics = false
    )
    @test first(problem_loss(registered, discretization)) ≈ first(problem_loss(traced, discretization))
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

parameterized_dynamics(x, p, t) = p[1] .* x
numeric_parameter_dynamics(x, p, t) = Float64(p[1]) .* x

@testset "Registered dynamics receive numeric parameters" begin
    @named traced = NeuralLyapunovPDESystem(parameterized_dynamics, lb, ub, spec; p = [2.0])
    reference, _ = problem_loss(traced, discretization)

    @testset "$(typeof(dynamics))" for dynamics in (
            parameterized_dynamics, numeric_parameter_dynamics, ODEFunction(parameterized_dynamics),
        )
        @named registered = NeuralLyapunovPDESystem(
            dynamics, lb, ub, spec; p = [2.0], trace_dynamics = false
        )
        loss, _ = problem_loss(registered, discretization)
        @test loss ≈ reference
    end

    @variables z₁(t_nounits) z₂(t_nounits)
    @parameters rate
    @named system = System(
        [D_nounits(z₁) ~ rate * z₁, D_nounits(z₂) ~ rate * z₂],
        t_nounits, [z₁, z₂], [rate]; initial_conditions = [rate => 2.0]
    )
    plant = mtkcompile(system; split = false)
    @named registered_system = NeuralLyapunovPDESystem(
        plant, [z ∈ (-1.0, 1.0) for z in unknowns(plant)], spec; trace_dynamics = false
    )
    @test first(problem_loss(registered_system, discretization)) ≈ reference

    @named registered = NeuralLyapunovPDESystem(
        parameterized_dynamics, lb, ub, spec; p = [2.0], trace_dynamics = false
    )
    estimating = PhysicsInformedNN([chain], strategy; init_params = [ps], init_states = [st], param_estim = true)
    traced_prob = discretize(traced, estimating)
    registered_prob = discretize(registered, estimating)
    loss(prob, θ) = prob.f(θ, prob.p)
    loss_at_two = loss(traced_prob, traced_prob.u0)
    for rate in (2.0, 3.0)
        θ = copy(traced_prob.u0)
        θ.p[1] = rate
        @test loss(registered_prob, θ) ≈ loss(traced_prob, θ)
        @test ForwardDiff.gradient(t -> loss(registered_prob, t), θ) ≈
            ForwardDiff.gradient(t -> loss(traced_prob, t), θ)
        rate == 3.0 && @test loss(traced_prob, θ) != loss_at_two
    end
end

@testset "Registered policy with a fixed actuator and $control_dim network outputs" for control_dim in (1, 2)
    control_structure = add_policy_search(
        structure, control_dim; control_structure = (phi_c, x, x0) -> [0.25, phi_c(x)[1]]
    )
    control_spec = NeuralLyapunovSpecification(
        control_structure, DontCheckNonnegativity(), AsymptoticStability()
    )
    dynamics(x, u, p, t) = [x[2] + u[1], -p[1] * x[1] + u[2]]
    chains = [Lux.Chain(Lux.Dense(2, 1)) for _ in 1:(1 + control_dim)]
    control_ps = [Lux.f64(Lux.setup(rng, c)[1]) for c in chains]
    control_disc = PhysicsInformedNN(chains, strategy; init_params = control_ps)

    @named traced = NeuralLyapunovPDESystem(dynamics, lb, ub, control_spec; p = [2.0])
    @named registered = NeuralLyapunovPDESystem(
        ODEInputFunction{false}(dynamics), lb, ub, control_spec; p = [2.0], trace_dynamics = false
    )
    reference, _ = problem_loss(traced, control_disc)
    loss, _ = problem_loss(registered, control_disc)
    @test loss ≈ reference
end

@testset "Registered dynamics with 12 states and 4 controls" begin
    nstate = 12
    control_structure = add_policy_search(structure, 4)
    control_spec = NeuralLyapunovSpecification(
        control_structure, DontCheckNonnegativity(), AsymptoticStability()
    )
    function dynamics(x, u, p, t)
        return [x[i] + u[mod1(i, length(u))] for i in eachindex(x)]
    end
    lower, upper = fill(-1.0, nstate), fill(1.0, nstate)
    chains = [Lux.Chain(Lux.Dense(nstate, 1)) for _ in 1:5]
    control_ps = [Lux.f64(Lux.setup(rng, c)[1]) for c in chains]
    control_disc = PhysicsInformedNN(chains, NeuralPDE.GridTraining(3.0); init_params = control_ps)

    @named traced = NeuralLyapunovPDESystem(dynamics, lower, upper, control_spec)
    @named registered = NeuralLyapunovPDESystem(
        dynamics, lower, upper, control_spec; trace_dynamics = false
    )
    @test first(problem_loss(registered, control_disc)) ≈ first(problem_loss(traced, control_disc))
end
