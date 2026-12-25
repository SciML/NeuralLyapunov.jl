using NeuralLyapunov, NeuralPDE, ModelingToolkitBase, Lux, SciMLBase, Symbolics
using ModelingToolkitBase: @named
using Optimization, OptimizationOptimisers
using StableRNGs
using Test, LinearAlgebra

println("Search exponential stability rate")

@testset "SearchExponentialStability construction" begin
    cond = SearchExponentialStability(; k0 = 0.5, weight = 1.0e-3)
    @test NeuralLyapunov.check_decrease(cond)
    @test cond.k0 == 0.5
    @test cond.weight == 1.0e-3
    @test_throws ArgumentError SearchExponentialStability(; k0 = 0.0)
    @test_throws ArgumentError SearchExponentialStability(; weight = -1.0)
    @test exponential_stability_rate(0.0) ≈ log(2)
    @test exponential_stability_rate([-2.0, 0.0]) ≈ log(2)
    @test_throws ArgumentError search_exponential_stability_loss(ExponentialStability(0.5))
end

@testset "SearchExponentialStability PDESystem" begin
    structure = NonnegativeStructure(1; δ = 0.1)
    minimization_condition = DontCheckNonnegativity()
    decrease_condition = SearchExponentialStability(; k0 = 0.2)
    spec = NeuralLyapunovSpecification(
        structure, minimization_condition, decrease_condition
    )
    dynamics = (x, p, t) -> -x
    @named pde = NeuralLyapunovPDESystem(dynamics, [-1.0], [1.0], spec)

    @test length(pde.ps) == 1
    @test occursin("k_exp", string(only(pde.ps)))
    k_exp = only(pde.ps)
    @test Float64(Symbolics.value(pde.initial_conditions[k_exp])) ≈ log(expm1(0.2))
    @test occursin("k_exp", string(only(pde.eqs)))

    # Fixed-rate construction is unchanged: no trainable PDE parameters.
    fixed_spec = NeuralLyapunovSpecification(
        structure, minimization_condition, ExponentialStability(0.5)
    )
    @named pde_fixed = NeuralLyapunovPDESystem(dynamics, [-1.0], [1.0], fixed_spec)
    @test isempty(pde_fixed.ps)

    # Parameterized dynamics keep only the searchable rate as a PDE parameter.
    parameterized = (x, p, t) -> -p[1] * x
    @named pde_param = NeuralLyapunovPDESystem(
        parameterized, [-1.0], [1.0], spec; p = [1.5], parameter_syms = [:a]
    )
    @test length(pde_param.ps) == 1
    @test occursin("k_exp", string(only(pde_param.ps)))
    @test string(only(pde_param.eqs)) != string(only(pde.eqs))
    @test_throws ArgumentError NeuralLyapunovPDESystem(
        parameterized,
        [-1.0],
        [1.0],
        spec;
        p = [1.5],
        parameter_syms = [:k_exp],
        name = :collide,
    )

    roa_spec = NeuralLyapunovSpecification(
        structure, minimization_condition, make_RoA_aware(decrease_condition)
    )
    @named pde_roa = NeuralLyapunovPDESystem(dynamics, [-1.0], [1.0], roa_spec)
    @test length(pde_roa.ps) == 1
    @test occursin("k_exp", string(only(pde_roa.ps)))
end

@testset "SearchExponentialStability trains a positive rate" begin
    rng = StableRNG(1)
    dynamics = (x, p, t) -> -x
    lb = [-1.0]
    ub = [1.0]
    chain = [Chain(Dense(1, 8, tanh), Dense(8, 1))]
    ps, st = Lux.setup(rng, chain)
    ps = Lux.f64(ps)
    st = Lux.f64(st)

    k0 = 0.2
    decrease_condition = SearchExponentialStability(; k0, weight = 1.0e-4)
    spec = NeuralLyapunovSpecification(
        NonnegativeStructure(1; δ = 0.1),
        DontCheckNonnegativity(),
        decrease_condition,
    )
    @named pde_system = NeuralLyapunovPDESystem(dynamics, lb, ub, spec)
    discretization = PhysicsInformedNN(
        chain,
        QuasiRandomTraining(200);
        init_params = ps,
        init_states = st,
        param_estim = true,
        additional_loss = search_exponential_stability_loss(decrease_condition),
    )
    prob = discretize(pde_system, discretization)
    @test exponential_stability_rate(prob.u0.p) ≈ k0

    res = Optimization.solve(prob, OptimizationOptimisers.Adam(0.05); maxiters = 400)
    k = exponential_stability_rate(res.u.p)
    @test isfinite(k)
    @test k > 0
    @test k > k0
end
