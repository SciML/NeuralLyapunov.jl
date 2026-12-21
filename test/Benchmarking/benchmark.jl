using NeuralPDE, NeuralLyapunov, Lux, NeuralLyapunovProblemLibrary, SciMLBase
import Optimization
using Integrals: GaussLegendre
using ModelingToolkit: unbound_inputs, mtkcompile, unknowns, @mtkcompile, @named
import Boltz.Layers: MLP
using OptimizationOptimisers: Adam
using StableRNGs, Random
using ComponentArrays: ComponentArray
using Test

include(joinpath(@__DIR__, "..", "periodic_embedding.jl"))

###################### Damped simple harmonic oscillator ######################
@testset "Simple harmonic oscillator benchmarking" begin
    println("Benchmark: Damped SHO")

    Random.seed!(200)

    # Define dynamics and domain

    "Simple Harmonic Oscillator Dynamics"
    function sho(state, p, t)
        ζ, ω_0 = p
        pos = state[1]
        vel = state[2]
        return vcat(vel, -2ζ * ω_0 * vel - ω_0^2 * pos)
    end
    lb = [-5.0, -2.0]
    ub = [5.0, 2.0]
    p = [0.5, 1.0]
    fixed_point = [0.0, 0.0]
    sho_dynamics = ODEFunction(sho; sys = SciMLBase.SymbolCache([:x, :v], [:ζ, :ω_0]))

    # Define neural network discretization
    dim_state = length(lb)
    dim_hidden = 10
    dim_output = 3
    chain = [MLP(dim_state, (dim_hidden, dim_hidden, 1), tanh) for _ in 1:dim_output]

    # Define training strategy
    strategy = QuasiRandomTraining(1000)

    # Define neural Lyapunov structure and corresponding minimization condition
    structure = NonnegativeStructure(dim_output; δ = 1.0e-6)
    minimization_condition = DontCheckNonnegativity(check_fixed_point = true)

    # Define Lyapunov decrease condition
    # Damped SHO has exponential decrease at a rate of k = ζ * ω_0, so we train to certify that
    decrease_condition = ExponentialStability(prod(p))

    # Construct neural Lyapunov specification
    spec = NeuralLyapunovSpecification(
        structure,
        minimization_condition,
        decrease_condition
    )

    # Define optimization parameters
    opt = Adam()
    optimization_args = [:maxiters => 450]

    # Run benchmark
    n = 200
    out = benchmark(
        sho_dynamics,
        lb,
        ub,
        spec,
        chain,
        strategy,
        opt;
        simulation_time = 100,
        n,
        p,
        optimization_args,
        ensemble_alg = EnsembleSerial()
    )
    cm = out.confusion_matrix

    # SHO is globally asymptotically stable
    @test sum(cm.Count[2:3]) == 0

    # Should accurately classify
    @test cm.Count[4] / sum(cm.Count) < 0.5

    # Training is slower than evaluation in this example, since the dynamics are so simple
    # and don't depend on the neural network
    @test out.training_time > out.evaluation_time

    # The initial conditions should span the state space, so the lowest x should be about
    # lb[1] and the highest x should be about ub[1] and similar for v
    Δx = (ub[1] - lb[1]) / n
    Δv = (ub[2] - lb[2]) / n
    @test minimum(out.data[!, "Initial x"]) < lb[1] + Δx
    @test maximum(out.data[!, "Initial x"]) > ub[1] - Δx
    @test minimum(out.data[!, "Initial v"]) < lb[2] + Δv
    @test maximum(out.data[!, "Initial v"]) > ub[2] - Δv
end

####################### Inverted pendulum policy search #######################
@testset "Policy search on inverted pendulum benchmarking" begin
    println("Benchmark: Inverted Pendulum - Policy Search")

    Random.seed!(200)

    # Define dynamics and domain
    function open_loop_pendulum_dynamics(x, u, p, t)
        θ, ω = x
        ζ, ω_0 = p
        τ = u[]
        return [
            ω
            -2ζ * ω_0 * ω - ω_0^2 * sin(θ) + τ
        ]
    end

    lb = [0.0, -2.0]
    ub = [2π, 2.0]
    upright_equilibrium = [π, 0.0]
    p = Float32[0.5, 1.0]
    state_syms = [:θ, :ω]
    parameter_syms = [:ζ, :ω_0]

    # Define neural network discretization
    # We use an input layer that is periodic with period 2π with respect to θ
    dim_state = length(lb)
    dim_hidden = 25
    dim_phi = 3
    dim_u = 1
    dim_output = dim_phi + dim_u
    chain = [
        Chain(
            WrappedFunction(periodic_embedding),
            MLP(dim_state + 1, (dim_hidden, dim_hidden, 1), tanh)
        ) for _ in 1:dim_output
    ]
    ps, st = Lux.setup(StableRNG(0), chain)

    # Define neural network discretization
    strategy = QuasiRandomTraining(10000)

    # Define neural Lyapunov structure and corresponding minimization condition
    periodic_pos_def = function (state, fixed_point)
        θ, ω = state
        θ_eq, ω_eq = fixed_point
        return (sin(θ) - sin(θ_eq))^2 + (cos(θ) - cos(θ_eq))^2 + 0.1 * (ω - ω_eq)^2
    end

    structure = PositiveSemiDefiniteStructure(
        dim_phi;
        pos_def = (x, x0) -> log(1.0 + periodic_pos_def(x, x0))
    )
    structure = add_policy_search(structure, dim_u)

    minimization_condition = DontCheckNonnegativity(check_fixed_point = false)

    # Define Lyapunov decrease condition
    decrease_condition = AsymptoticStability(strength = periodic_pos_def)

    # Construct neural Lyapunov specification
    spec = NeuralLyapunovSpecification(
        structure,
        minimization_condition,
        decrease_condition
    )

    # Define optimization parameters
    opt = [Adam(0.05), Adam(0.001)]
    n_user_callback_calls = Ref(0)
    user_callback = (state, loss) -> (n_user_callback_calls[] += 1; false)
    optimization_args = [[:maxiters => 300, :callback => user_callback], [:maxiters => 300]]

    # Run benchmark
    endpoint_check = (x) -> ≈([sin(x[1]), cos(x[1]), x[2]], [0, -1, 0], atol = 5.0e-3)
    classifier = (V, V̇, x) -> V̇ < zero(V̇) || endpoint_check(x)
    benchmarking_results = benchmark(
        open_loop_pendulum_dynamics,
        lb,
        ub,
        spec,
        chain,
        strategy,
        opt;
        simulation_time = 200,
        n = 200,
        fixed_point = upright_equilibrium,
        p,
        optimization_args,
        state_syms,
        parameter_syms,
        endpoint_check,
        classifier,
        init_params = ps
    )

    # Resulting controller should drive more states to equilibrium than not
    cm = benchmarking_results.confusion_matrix
    @test cm.Count[1] + cm.Count[4] > sum(cm.Count[2:3])

    # Resulting classifier should be accurate
    @test (cm.Count[1] + cm.Count[3]) / sum(cm.Count) > 0.9

    # Generate numerical Lyapunov function for testing
    (V, V̇) = get_numerical_lyapunov_function(
        benchmarking_results.phi,
        benchmarking_results.θ,
        structure,
        open_loop_pendulum_dynamics,
        upright_equilibrium;
        p
    )

    # Check V samples
    θis = benchmarking_results.data[!, "Initial θ"]
    ωis = benchmarking_results.data[!, "Initial ω"]
    states = map(collect, zip(θis, ωis))
    V_samples = benchmarking_results.data[!, "V"]
    @test all(V.(states) .== benchmarking_results.V.(states) .== V_samples)

    # Check V̇ samples
    V̇_samples = benchmarking_results.data[!, "dVdt"]
    @test all(V̇.(states) .== benchmarking_results.V̇.(states) .== V̇_samples)

    # Check actual classification
    θfs = benchmarking_results.data[!, "Final θ"]
    ωfs = benchmarking_results.data[!, "Final ω"]
    endpoints = map(collect, zip(θfs, ωfs))
    actual = benchmarking_results.data[!, "Actually in RoA"]
    @test all(endpoint_check.(endpoints) .== actual)

    # Check predicted classification
    predicted = benchmarking_results.data[!, "Predicted in RoA"]
    @test all(classifier.(V_samples, V̇_samples, states) .== predicted)

    # Losses are logged every 50 iterations, counted across both 300-iteration passes
    losses = benchmarking_results.training_losses
    @test losses.Iteration == 50:50:600
    @test all(isfinite, losses.Loss)
    @test last(losses.Loss) < first(losses.Loss)

    # A user-supplied callback still runs alongside the loss logging
    @test n_user_callback_calls[] ≥ 300
end

############################### Damped pendulum ###############################
@testset "Damped pendulum (ODESystem) benchmarking" begin
    println("Benchmark: Damped Pendulum (ODESystem)")

    # Define dynamics and domain
    @mtkcompile damped_pendulum = Pendulum(; driven = false, defaults = Float32[5.0, 1.0])
    θ, ω = unknowns(damped_pendulum)

    bounds = [
        θ ∈ Float32.((-π, π)),
        ω ∈ (-10.0f0, 10.0f0),
    ]

    # Define neural network discretization
    # We use an input layer that is periodic with period 2π with respect to θ
    dim_state = length(bounds)
    dim_hidden = 15
    dim_output = 2
    chain = [
        Chain(
            WrappedFunction(periodic_embedding),
            MLP(dim_state + 1, (dim_hidden, dim_hidden, 1), tanh)
        ) for _ in 1:dim_output
    ]

    # Define neural network discretization
    strategy = QuadratureTraining(; quadrature_alg = GaussLegendre(n = 30))

    # Define neural Lyapunov structure and corresponding minimization condition
    periodic_pos_def = function (state, fixed_point)
        θ, ω = state
        θ_eq, ω_eq = fixed_point
        return (sin(θ) - sin(θ_eq))^2 + (cos(θ) - cos(θ_eq))^2 + (ω - ω_eq)^2
    end
    structure = PositiveSemiDefiniteStructure(
        dim_output;
        pos_def = (x, x0) -> log(1 + periodic_pos_def(x, x0))
    )
    minimization_condition = DontCheckNonnegativity(check_fixed_point = false)

    # Define Lyapunov decrease condition
    decrease_condition = AsymptoticStability(strength = periodic_pos_def)

    # Construct neural Lyapunov specification
    spec = NeuralLyapunovSpecification(
        structure,
        minimization_condition,
        decrease_condition
    )

    # Define optimization parameters
    opt = Adam()
    optimization_args = [:maxiters => 600]

    # Run benchmark
    n = 200
    out = benchmark(
        damped_pendulum,
        bounds,
        spec,
        chain,
        strategy,
        opt;
        simulation_time = 300,
        n,
        optimization_args,
        endpoint_check = (x) -> ≈([sin(x[1]), cos(x[1]), x[2]], [0, 1, 0], atol = 1.0e-3),
        rng = StableRNG(0)
    )
    cm = out.confusion_matrix

    # Damped pendulum is globally asymptotically stable, except at upright equilibrium
    @test sum(cm.Count[2:3]) == 0

    # Should accurately classify
    @test cm.Count[4] / sum(cm.Count) < 0.5

    # The initial conditions should span the state space, so the lowest θ should be about -π
    # and the highest θ should be about π and the lowest ω should be about -10 and the
    # highest ω should be about 10
    Δθ = 2.0f0 * π / n
    Δω = 20.0f0 / n
    @test minimum(out.data[!, "Initial θ"]) < -π + Δθ
    @test maximum(out.data[!, "Initial θ"]) > π - Δθ
    @test minimum(out.data[!, "Initial θˍt"]) < -10.0f0 + Δω
    @test maximum(out.data[!, "Initial θˍt"]) > 10.0f0 - Δω
end

####################### Inverted pendulum policy search #######################
@testset "Policy search on inverted pendulum (ODESystem) benchmarking" begin
    println("Benchmark: Inverted Pendulum - Policy Search (ODESystem)")

    Random.seed!(200)

    # Define dynamics and domain
    p = [0.5, 1.0]
    @named driven_pendulum = Pendulum(; driven = true, defaults = p)
    τ, = unbound_inputs(driven_pendulum)
    driven_pendulum = mtkcompile(driven_pendulum; inputs = [τ], split = false)
    θ, ω = unknowns(driven_pendulum)
    @assert string(θ) == "θ(t)"

    bounds = [
        ω ∈ (-2.0, 2.0),
        θ ∈ (0, 2π),
    ]

    upright_equilibrium = [π, 0.0]

    # Define neural network discretization
    # We use an input layer that is periodic with period 2π with respect to θ
    dim_state = length(bounds)
    dim_hidden = 25
    dim_phi = 3
    dim_u = 1
    dim_output = dim_phi + dim_u
    chain = [
        Chain(
            WrappedFunction(periodic_embedding),
            MLP(dim_state + 1, (dim_hidden, dim_hidden, 1), tanh)
        ) for _ in 1:dim_output
    ]
    ps, st = Lux.setup(StableRNG(0), chain)
    ps = ps |> f64

    # Define neural network discretization
    strategy = QuasiRandomTraining(10000)

    # Define neural Lyapunov structure and corresponding minimization condition
    periodic_pos_def = function (state, fixed_point)
        θ, ω = state
        θ_eq, ω_eq = fixed_point
        return (sin(θ) - sin(θ_eq))^2 + (cos(θ) - cos(θ_eq))^2 + 0.1 * (ω - ω_eq)^2
    end

    structure = PositiveSemiDefiniteStructure(
        dim_phi;
        pos_def = (x, x0) -> log(1.0 + periodic_pos_def(x, x0))
    )
    structure = add_policy_search(structure, dim_u)

    minimization_condition = DontCheckNonnegativity(check_fixed_point = false)

    # Define Lyapunov decrease condition
    decrease_condition = AsymptoticStability(strength = periodic_pos_def)

    # Construct neural Lyapunov specification
    spec = NeuralLyapunovSpecification(
        structure,
        minimization_condition,
        decrease_condition
    )

    # Define optimization parameters
    # A low-learning-rate refinement phase follows the initial Adam(0.05) phase so
    # the policy converges to a deeper, more reproducible minimum. A single short
    # Adam(0.05) phase leaves the classifier accuracy hovering just around the 0.9
    # acceptance threshold, which floating-point non-determinism across Julia
    # versions can tip below it; the refinement phase restores a comfortable margin.
    opt = [Adam(0.05), Adam(0.001)]
    optimization_args = [[:maxiters => 300], [:maxiters => 300]]

    # Run benchmark
    endpoint_check = (x) -> ≈([sin(x[1]), cos(x[1]), x[2]], [0, -1, 0], atol = 5.0e-3)
    n = 200
    out = benchmark(
        driven_pendulum,
        bounds,
        spec,
        chain,
        strategy,
        opt;
        simulation_time = 200,
        n,
        fixed_point = upright_equilibrium,
        optimization_args,
        endpoint_check,
        init_params = ps
    )
    cm = out.confusion_matrix

    # Resulting controller should drive more states to equilibrium than not
    @test cm.Count[1] + cm.Count[4] > sum(cm.Count[2:3])

    # Resulting classifier should be accurate
    @test (cm.Count[1] + cm.Count[3]) / sum(cm.Count) > 0.9

    # The initial conditions should span the state space, so the lowest θ should be about -π
    # and the highest θ should be about π and the lowest ω should be about -2 and the
    # highest ω should be about 2
    Δθ = 2.0f0 * π / n
    Δω = 4.0f0 / n
    @test minimum(out.data[!, "Initial θ"]) < 0 + Δθ
    @test maximum(out.data[!, "Initial θ"]) > 2π - Δθ
    @test minimum(out.data[!, "Initial θˍt"]) < -2.0f0 + Δω
    @test maximum(out.data[!, "Initial θˍt"]) > 2.0f0 - Δω
end

struct CallbackFreeTestOptimizer
    calls::Base.RefValue{Int}
    seen_maxiters::Base.RefValue{Any}
end
CallbackFreeTestOptimizer() = CallbackFreeTestOptimizer(Ref(0), Ref{Any}(nothing))
SciMLBase.allowscallback(::CallbackFreeTestOptimizer) = false
SciMLBase.requiresbounds(::CallbackFreeTestOptimizer) = false
SciMLBase.allowsbounds(::CallbackFreeTestOptimizer) = false

function SciMLBase.__solve(
        prob::SciMLBase.OptimizationProblem,
        opt::CallbackFreeTestOptimizer;
        maxiters = nothing,
        kwargs...
    )
    opt.calls[] += 1
    opt.seen_maxiters[] = maxiters
    u = copy(prob.u0)
    cache = Optimization.OptimizationCache(prob, opt; maxiters, kwargs...)
    return SciMLBase.build_solution(cache, opt, u, prob.f(u, prob.p))
end

@testset "Callback-free optimizer benchmarking" begin
    println("Benchmark: Callback-free optimizer")

    f(x, p, t) = -x
    spec = NeuralLyapunovSpecification(
        NoAdditionalStructure(),
        DontCheckNonnegativity(),
        AsymptoticStability()
    )
    chain = AdditiveLyapunovNet(Dense(1 => 2, tanh); dim_ϕ = 2, fixed_point = [0.0])
    strategy = GridTraining(0.5)

    single_opt = CallbackFreeTestOptimizer()
    out_single = benchmark(
        f,
        [-1.0],
        [1.0],
        spec,
        chain,
        strategy,
        single_opt;
        n = 4,
        simulation_time = 1.0,
        optimization_args = [:maxiters => 2],
        ensemble_alg = EnsembleSerial()
    )
    @test single_opt.calls[] == 1
    @test single_opt.seen_maxiters[] == 2
    @test size(out_single.data, 1) == 4
    @test sum(out_single.confusion_matrix.Count) == 4
    @test isempty(out_single.training_losses)

    user_callback_calls = Ref(0)
    user_callback = (state, loss) -> (user_callback_calls[] += 1; false)
    mixed_opt = CallbackFreeTestOptimizer()
    out_mixed = benchmark(
        f,
        [-1.0],
        [1.0],
        spec,
        chain,
        strategy,
        [mixed_opt, Adam(0.01)];
        n = 4,
        simulation_time = 1.0,
        optimization_args = [[:maxiters => 2], [:maxiters => 3, :callback => user_callback]],
        log_frequency = 1,
        ensemble_alg = EnsembleSerial()
    )
    @test mixed_opt.calls[] == 1
    @test mixed_opt.seen_maxiters[] == 2
    @test size(out_mixed.data, 1) == 4
    @test sum(out_mixed.confusion_matrix.Count) == 4
    @test user_callback_calls[] ≥ 3
    @test out_mixed.training_losses.Iteration == 1:3

    shared_opt = CallbackFreeTestOptimizer()
    out_shared_args = benchmark(
        f,
        [-1.0],
        [1.0],
        spec,
        chain,
        strategy,
        [Adam(0.01), shared_opt];
        n = 4,
        simulation_time = 1.0,
        optimization_args = [:maxiters => 2],
        log_frequency = 1,
        ensemble_alg = EnsembleSerial()
    )
    @test shared_opt.calls[] == 1
    @test shared_opt.seen_maxiters[] == 2
    @test size(out_shared_args.data, 1) == 4
    @test out_shared_args.training_losses.Iteration == 1:2
end

decay(x, p, t) = -x
decay_spec(structure, decrease = AsymptoticStability()) = NeuralLyapunovSpecification(
    structure, DontCheckNonnegativity(), decrease
)
function decay_benchmark(
        chain, strategy, opt;
        dim = 1, dim_output = 1, decrease = AsymptoticStability(), kwargs...
    )
    structure = dim_output == 1 ? NoAdditionalStructure() : NonnegativeStructure(dim_output)
    return benchmark(
        decay, fill(-1.0, dim), fill(1.0, dim), decay_spec(structure, decrease), chain, strategy, opt;
        n = 4, simulation_time = 1.0, ensemble_alg = EnsembleSerial(), kwargs...
    )
end

# NeuralPDE's wrapped solution would hold 100^6 evaluation points per network
@testset "Six-state benchmarking" begin
    out = decay_benchmark(
        Dense(6 => 1, tanh), StochasticTraining(4), Adam(); dim = 6,
        optimization_args = (; maxiters = 2), log_frequency = 1
    )
    @test size(out.data, 1) == 4
    @test out.training_losses.Iteration == 1:2
end

@testset "Trained parameters as initial parameters" for chain in (
        [Dense(1 => 1, tanh), Chain(Dense(1 => 3, tanh), Dense(3 => 1))], Dense(1 => 2, tanh),
    )
    run(; kwargs...) = decay_benchmark(
        chain, GridTraining(0.5), CallbackFreeTestOptimizer(); dim_output = 2, kwargs...
    )
    θ = run().θ
    doubled = map(x -> 2 .* x, θ)
    @test run(; init_params = θ).θ == θ
    @test run(; init_params = doubled).θ == doubled
    # Only separate networks can have different parameters
    different = merge(θ, (; φ2 = 2 .* θ.φ2))
    if chain isa Vector
        @test run(; init_params = different).θ == different
    else
        @test_throws ArgumentError run(; init_params = different)
    end
end

@testset "Layers named like networks" begin
    chain = Chain(; φ1 = Dense(1 => 2, tanh), φ2 = Dense(2 => 1))
    init_params = f64(Lux.initialparameters(StableRNG(0), chain))
    out = decay_benchmark(chain, GridTraining(0.5), CallbackFreeTestOptimizer(); init_params)
    @test length(out.θ.φ1) == 7
end

# A layer whose own parameters are named like networks
struct NetworkNamedParameters <: Lux.AbstractLuxLayer end
Lux.initialparameters(::AbstractRNG, ::NetworkNamedParameters) = (; φ1 = [1.0], φ2 = [2.0])
(::NetworkNamedParameters)(x, ps, st) = ps.φ1 .* x .+ ps.φ2 .* x .^ 2, st

@testset "Parameters named like networks" begin
    out = decay_benchmark(NetworkNamedParameters(), GridTraining(0.5), CallbackFreeTestOptimizer())
    @test out.θ.φ1 == [1.0, 2.0]
end

@testset "Parameter fields in another order" begin
    weight, bias = [2.0;;], [5.0]
    run(init_params) = decay_benchmark(
        Dense(1 => 1), GridTraining(0.5), CallbackFreeTestOptimizer(); init_params
    )
    out = run((; bias, weight))
    @test only(out.V([3.0])) == 11
    @test out.θ == run((; weight, bias)).θ
    @test_throws "has the fields" run((; weight))
end

@testset "Parameters saved by NeuralLyapunov 0.4" begin
    chain = [Dense(1 => 1, tanh), Dense(1 => 1)]
    ps = [f64(Lux.initialparameters(StableRNG(i), chain[i])) for i in 1:2]
    saved = ComponentArray(; φ1 = ComponentArray(ps[1]), φ2 = ComponentArray(ps[2]))
    run(init_params) = decay_benchmark(
        chain, GridTraining(0.5), CallbackFreeTestOptimizer(); dim_output = 2, init_params
    ).θ
    @test run(saved) == run(ps)
end

@testset "Reversed outer network keys" for pack in (identity, ComponentArray)
    chain = [Dense(1 => 1, tanh), Dense(1 => 1)]
    first_params = (; weight = [2.0;;], bias = [5.0])
    second_params = (; weight = [3.0;;], bias = [7.0])
    out = decay_benchmark(
        chain, GridTraining(0.5), CallbackFreeTestOptimizer(); dim_output = 2,
        init_params = pack((; φ2 = second_params, φ1 = first_params))
    )
    @test out.θ.φ1 == [2.0, 5.0]
    @test out.θ.φ2 == [3.0, 7.0]
    @test only(out.V([3.0])) ≈ tanh(11.0)^2 + 16.0^2
end

@testset "Network dimension probe on a positive domain" begin
    chain = Chain(WrappedFunction(x -> sqrt.(x .- 0.5)), Dense(1 => 1, tanh))
    out = benchmark(
        (x, p, t) -> 1.5 .- x, [1.0], [2.0], decay_spec(NoAdditionalStructure()),
        chain, GridTraining(0.25), CallbackFreeTestOptimizer();
        fixed_point = [1.5], n = 4, simulation_time = 1.0, ensemble_alg = EnsembleSerial()
    )
    @test size(out.data, 1) == 4
end

@testset "Network dimension probe with Float32 parameters" begin
    function features(x)
        eltype(x) === Float64 && error("Float64 input is unsupported")
        return x
    end
    chain = Chain(WrappedFunction(features), Dense(1 => 1, tanh))
    init_params = f32(Lux.initialparameters(StableRNG(0), chain))
    out = decay_benchmark(
        chain, GridTraining(0.5), CallbackFreeTestOptimizer(); init_params
    )
    @test size(out.data, 1) == 4
    @test eltype(out.θ.φ1) == Float32
end

@testset "Network dimension probe uses the initial weights" begin
    chain = Chain(Dense(1 => 1), WrappedFunction(x -> log1p.(x)))
    run(; kwargs...) = benchmark(
        (x, p, t) -> 5 .- x, [4.0], [6.0], decay_spec(NoAdditionalStructure()),
        chain, GridTraining(0.25), Adam(0.001);
        fixed_point = [5.0], n = 4, simulation_time = 1.0, ensemble_alg = EnsembleSerial(),
        optimization_args = (; maxiters = 3), kwargs...
    )
    out = run(; rng = StableRNG(42))
    for result in (out, run(; init_params = out.θ))
        @test size(result.data, 1) == 4
        @test isfinite(only(result.V̇([4.5])))
        w, b = result.θ.φ1
        @test only(result.V([5.0])) ≈ log1p(5w + b)
    end
end

@testset "Network output dimensions" begin
    @test_throws DimensionMismatch decay_benchmark(
        Dense(1 => 2), GridTraining(0.5), CallbackFreeTestOptimizer()
    )
    @test_throws DimensionMismatch decay_benchmark(
        [Dense(1 => 2), Dense(1 => 1)], GridTraining(0.5), CallbackFreeTestOptimizer();
        dim_output = 2
    )
    @test_throws DimensionMismatch decay_benchmark(
        Dense(1 => 1), GridTraining(0.5), CallbackFreeTestOptimizer(); dim_output = 2
    )
end

# Returns the trained parameters in Float64, as NLopt does
struct WideningTestOptimizer end
SciMLBase.allowscallback(::WideningTestOptimizer) = false
SciMLBase.requiresbounds(::WideningTestOptimizer) = false
SciMLBase.allowsbounds(::WideningTestOptimizer) = false

function SciMLBase.__solve(
        prob::SciMLBase.OptimizationProblem, opt::WideningTestOptimizer;
        maxiters = nothing, kwargs...
    )
    cache = Optimization.OptimizationCache(prob, opt; maxiters, kwargs...)
    u = Float64.(prob.u0)
    return SciMLBase.build_solution(cache, opt, u, prob.f(prob.u0, prob.p))
end

@testset "Evaluation keeps the parameters of training for wider results" begin
    # Both parameters round to the same Float32
    out = benchmark(
        (x, p, t) -> (p[1] - p[2]) .* x, [-1.0], [1.0], decay_spec(NoAdditionalStructure()),
        Dense(1 => 1), GridTraining(0.5), WideningTestOptimizer();
        p = [100000001.0, 100000000.0], n = 4,
        init_params = (; weight = [1.0f0;;], bias = [0.0f0]), simulation_time = 0.1,
        ensemble_alg = EnsembleSerial()
    )
    @test eltype(out.θ.φ1) == Float64
    @test only(out.V̇([1.0])) == 0
    @test Matrix(out.data[:, r"^Final "]) == Matrix(out.data[:, r"^Initial "])
end

@testset "Network without parameters" begin
    structure = add_policy_search(NoAdditionalStructure(), 1)
    @test_throws "needs parameters" benchmark(
        (x, u, p, t) -> u, [-1.0], [1.0], decay_spec(structure),
        [Dense(1 => 1), WrappedFunction(x -> -x)], GridTraining(0.5),
        CallbackFreeTestOptimizer(); n = 4, simulation_time = 1.0,
        ensemble_alg = EnsembleSerial()
    )
end

@testset "Arguments per optimization pass ($(eltype(args)))" for args in (
        [(; maxiters = 2), (; maxiters = 3)], [Dict(:maxiters => 2), Dict(:maxiters => 3)],
        [[:maxiters => 2], [:maxiters => 3]], [(; maxiters = 2), [:maxiters => 3]],
    )
    out = decay_benchmark(
        Dense(1 => 1, tanh), GridTraining(0.5), [Adam(0.01), Adam(0.001)];
        optimization_args = args, log_frequency = 1
    )
    @test out.training_losses.Iteration == 1:5
    @test_throws ArgumentError decay_benchmark(
        Dense(1 => 1, tanh), GridTraining(0.5), [Adam(0.01), Adam(0.001)];
        optimization_args = args[1:1]
    )
end

@testset "Evaluation uses the parameters of the training problem" begin
    # Both parameters round to the same Float32
    out = benchmark(
        (x, p, t) -> (p[1] - p[2]) .* x, [-1.0], [1.0], decay_spec(NoAdditionalStructure()),
        Dense(1 => 1), GridTraining(0.5), Adam(0.0); p = [100000001, 100000000], n = 4,
        init_params = (; weight = [1.0f0;;], bias = [0.0f0]),
        optimization_args = (; maxiters = 1), simulation_time = 0.1,
        ensemble_alg = EnsembleSerial()
    )
    @test only(out.V̇([1.0f0])) == 0
end

@testset "Parameterless network" begin
    chain = WrappedFunction(x -> sum(abs2, x; dims = 1))
    @test_throws "no parameters to train" decay_benchmark(
        chain, GridTraining(0.5), CallbackFreeTestOptimizer(); init_params = (;)
    )
end

# Global, because the ensemble simulation copies whatever the dynamics capture
const POLICY_FIXED_POINTS = Set{Vector{Float64}}()
function recording_control_structure(phi, x, x0)
    x0 isa AbstractVector{<:AbstractFloat} && push!(POLICY_FIXED_POINTS, x0)
    return phi(x) .* (x .- x0)
end

@testset "Float32 policy search with Float64 fixed point and mixed parameters" begin
    empty!(POLICY_FIXED_POINTS)
    structure = add_policy_search(
        NoAdditionalStructure(), 1; control_structure = recording_control_structure
    )
    chain = [Chain(Dense(1 => 4, tanh), Dense(4 => 1)) for _ in 1:2]
    out = benchmark(
        (x, u, p, t) -> (p[1] + p[2]) .* u, [-1.0], [1.0], decay_spec(structure),
        chain, GridTraining(0.5), Adam(0.01); p = Real[0.3, 1], n = 4, fixed_point = [0.1],
        init_params = [Lux.initialparameters(StableRNG(i), chain[i]) for i in 1:2],
        optimization_args = (; maxiters = 2), simulation_time = 1.0,
        ensemble_alg = EnsembleSerial(), log_frequency = 1
    )
    @test eltype(out.θ.φ1) == Float32
    @test eltype(out.training_losses.Loss) == Float32
    # Evaluation and simulation use the user's fixed point, where the control input is zero
    @test POLICY_FIXED_POINTS == Set([[0.1]])
    @test only(out.V̇([0.1])) == 0
    @test only(out.V̇([0.5f0])) != 0
end

# Records the loss at each evaluation; its callback state has no parameters or iteration
struct MinimalStateTestOptimizer
    losses::Vector{Float64}
end
SciMLBase.allowscallback(::MinimalStateTestOptimizer) = true
SciMLBase.requiresbounds(::MinimalStateTestOptimizer) = false
SciMLBase.allowsbounds(::MinimalStateTestOptimizer) = false

function SciMLBase.__solve(
        prob::SciMLBase.OptimizationProblem, opt::MinimalStateTestOptimizer;
        callback, maxiters, kwargs...
    )
    for _ in 1:maxiters
        push!(opt.losses, prob.f(prob.u0, prob.p))
        callback((; iter = 0, u = prob.u0, p = nothing), last(opt.losses))
    end
    cache = Optimization.OptimizationCache(prob, opt; maxiters, kwargs...)
    return SciMLBase.build_solution(cache, opt, copy(prob.u0), last(opt.losses))
end

@testset "Resampling" begin
    optimization_args = (; maxiters = 4)
    # Without a rectifier, the loss is not zero wherever the decrease condition holds
    decrease = AsymptoticStability(; rectifier = identity)
    function train(strategy, opt; dim = 1)
        chain = Dense(dim => 1, tanh)
        init_params = Lux.initialparameters(StableRNG(0), chain)
        return decay_benchmark(
            chain, strategy, opt; dim, init_params, decrease, optimization_args, log_frequency = 1
        )
    end

    opt = MinimalStateTestOptimizer(Float64[])
    out = train(StochasticTraining(4), opt)
    @test allequal(opt.losses)
    @test out.training_losses.Iteration == 0:3
    @test out.training_losses.Loss == opt.losses

    # With a zero step, only new collocation points change the loss.
    # One-dimensional Latin hypercube draws only permute the same set of points.
    for (strategy, dim) in ((StochasticTraining(4), 1), (QuasiRandomTraining(16), 2))
        out = train(strategy, [Adam(0.0), Adam(0.0)]; dim)
        @test out.training_losses.Iteration == 1:8
        losses = out.training_losses.Loss
        @test allunique(losses[1:4]) && allunique(losses[5:8])
    end

    @test_logs (:warn, r"ignores `minibatch`") match_mode = :any train(
        QuasiRandomTraining(4; resampling = false, minibatch = 3), Adam(0.0)
    )

    opt = MinimalStateTestOptimizer(Float64[])
    train(GridTraining(0.5), opt)
    @test allequal(opt.losses)

    @test_logs (:warn, r"does not support callbacks") match_mode = :any train(
        StochasticTraining(4), CallbackFreeTestOptimizer()
    )
end

@testset "Float32 networks with Float64 system parameters" begin
    damped(x, p, t) = [x[2], -p[1] * x[1] - p[2] * x[2]]
    chain = [Chain(Dense(2 => 8, tanh), Dense(8 => 1)) for _ in 1:2]
    init_params = [Lux.initialparameters(StableRNG(i), chain[i]) for i in 1:2]
    loss_types = Type[]
    callback(state, loss) = (push!(loss_types, typeof(loss)); false)
    out = benchmark(
        damped, [-1.0, -1.0], [1.0, 1.0], decay_spec(NonnegativeStructure(2)),
        chain, QuasiRandomTraining(64), Adam(0.01f0); p = [1.1, 0.3], init_params,
        optimization_args = (; maxiters = 3, callback), n = 4, simulation_time = 1.0,
        ensemble_alg = EnsembleSerial(), log_frequency = 1
    )
    @test eltype(out.θ.φ1) == Float32
    @test unique(loss_types) == [Float32]
end

# Records the differentiation backend of the problem it solves
struct ADTypeRecorder
    adtype::Base.RefValue{Any}
end
SciMLBase.allowscallback(::ADTypeRecorder) = false
SciMLBase.requiresbounds(::ADTypeRecorder) = false
SciMLBase.allowsbounds(::ADTypeRecorder) = false

function SciMLBase.__solve(
        prob::SciMLBase.OptimizationProblem, opt::ADTypeRecorder; maxiters = nothing, kwargs...
    )
    opt.adtype[] = prob.f.adtype
    cache = Optimization.OptimizationCache(prob, opt; maxiters, kwargs...)
    return SciMLBase.build_solution(cache, opt, copy(prob.u0), prob.f(prob.u0, prob.p))
end

@testset "Differentiation backend $(nameof(typeof(adtype)))" for adtype in (
        AutoZygote(), AutoForwardDiff(),
    )
    recorder = ADTypeRecorder(Ref{Any}(nothing))
    decay_benchmark(Dense(1 => 2, tanh), GridTraining(0.5), recorder; dim_output = 2, adtype)
    @test recorder.adtype[] == adtype
    out = decay_benchmark(
        Dense(1 => 2, tanh), GridTraining(0.5), Adam(0.01); dim_output = 2, adtype,
        optimization_args = (; maxiters = 3), log_frequency = 1
    )
    losses = out.training_losses.Loss
    @test length(losses) == 3 && all(isfinite, losses)
    @test issorted(losses; rev = true) && last(losses) < first(losses)
end

@testset "Simulated policy keeps a small control correction" begin
    # In Float32, 1e8 - x rounds to 1e8 and the state would not move
    structure = add_policy_search(
        NoAdditionalStructure(), 1; control_structure = (phi, x, x0) -> 1.0e8 .- x
    )
    chain = [Dense(1 => 1) for _ in 1:2]
    out = benchmark(
        (x, u, p, t) -> u .- eltype(u)(1.0e8), [-1.0], [1.0], decay_spec(structure), chain,
        GridTraining(0.5), CallbackFreeTestOptimizer(); n = 4, simulation_time = 20.0,
        init_params = [Lux.initialparameters(StableRNG(i), chain[i]) for i in 1:2],
        ensemble_alg = EnsembleSerial()
    )
    @test eltype(out.θ.φ1) == Float32
    @test all(x -> abs(x) < 1.0e-3, Matrix(out.data[:, r"^Final "]))
end
