using NeuralLyapunov, NeuralPDE, Lux, ModelingToolkit
import Optimization
using OptimizationOptimisers: Adam
using StableRNGs: StableRNG
using Test

fixed_point = [0.5, -0.25]
states = [0.5 -1.0 0.0 1.0; -0.25 0.75 0.0 1.0]

spec = NeuralLyapunovSpecification(
    NoAdditionalStructure(),
    DontCheckNonnegativity(check_fixed_point = false),
    AsymptoticStability()
)
# Unstable dynamics give a nonzero loss, so training has a gradient to follow
@named pde_system = NeuralLyapunovPDESystem(
    (x, p, t) -> x - fixed_point, [-1.0, -1.0], [1.0, 1.0], spec; fixed_point
)

sos(x) = sum(abs2, x; dims = 1)
additive = AdditiveLyapunovNet(Dense(2 => 3, tanh); dim_ϕ = 3, fixed_point)
multiplicative = MultiplicativeLyapunovNet(Dense(2 => 3, tanh); fixed_point)
cases = [
    ("AdditiveLyapunovNet", additive, (ϕ, x, x0) -> sos(ϕ(x) .- ϕ(x0)) .+ sos(x .- x0)),
    (
        "MultiplicativeLyapunovNet", multiplicative,
        (ϕ, x, x0) -> (1 .+ sos(ϕ(x))) .* sos(x .- x0),
    ),
]

@testset "$name with PhysicsInformedNN ($T)" for (name, chain, reference) in cases,
        (T, convert_precision) in ((Float32, f32), (Float64, f64))
    ps = convert_precision(Lux.initialparameters(StableRNG(0), chain))
    discretization = PhysicsInformedNN(chain, GridTraining(T(0.5)); init_params = ps)
    prob = discretize(pde_system, discretization)
    phi, θ = get_network_and_parameters(prob, prob.u0)

    (; weight, bias) = ps.layer_1.layer_1
    ϕ(x) = tanh.(weight * x .+ bias)
    output = phi[1](T.(states), θ.φ1)
    @test eltype(output) == T
    @test output ≈ reference(ϕ, T.(states), T.(fixed_point))
    @test phi[1](T.(fixed_point), θ.φ1) == [0]

    res = Optimization.solve(prob, Adam(T(0.01)); maxiters = 3)
    @test res.original_sol.objective < prob.f(prob.u0, prob.p)
end

@testset "Lyapunov-Net fixed point precision ($name)" for (name, build_net) in (
        ("AdditiveLyapunovNet", x0 -> AdditiveLyapunovNet(NoOpLayer(); fixed_point = x0)),
        ("MultiplicativeLyapunovNet", x0 -> MultiplicativeLyapunovNet(NoOpLayer(); fixed_point = x0)),
    )
    # 0.1 is rounded differently in each precision
    x0 = BigFloat("0.1"; precision = 128)
    for T_layer in (Float32, Float64, BigFloat), T in (Float32, Float64, BigFloat)
        net = build_net([T_layer(x0)])
        ps, st = Lux.setup(StableRNG(0), net)
        V(x) = only(first(net([x], ps, st)))
        @test V(T(T_layer(x0))) isa T
        @test V(T(T_layer(x0))) == 0
        @test V(T(T_layer(x0)) + T(0.5)) > 0
    end
    # A fixed point is not rounded below the precision it was given in
    net = build_net([x0])
    ps, st = Lux.setup(StableRNG(0), net)
    @test only(first(net([BigFloat(Float64(x0))], ps, st))) > 0
end

@testset "Float32 training with a Float64 fixed point" begin
    chain = AdditiveLyapunovNet(Dense(2 => 3, tanh); dim_ϕ = 3, fixed_point = [0.1, 0.0])
    discretization = PhysicsInformedNN(
        chain, GridTraining(0.5f0); init_params = Lux.initialparameters(StableRNG(0), chain)
    )
    prob = discretize(pde_system, discretization)
    phi, θ = get_network_and_parameters(prob, prob.u0)
    @test phi[1](Float32[0.1, 0.0], θ.φ1) == Float32[0.0]
    @test eltype(phi[1](Float32[0.1, 0.0], θ.φ1)) == Float32
end

@testset "Device transfer keeps the element type ($T)" for T in (Float32, Float64)
    x = T[0.1, 0.2]
    moved = NeuralLyapunov._to_device(f32, x)
    @test moved == x
    @test eltype(moved) == T
end

@testset "Lyapunov-Net layer interface ($(nameof(build_net)))" for build_net in (
        AdditiveLyapunovNet, MultiplicativeLyapunovNet, VanishAt,
    )
    x0 = [0.5, -0.25]
    build(x0, ϕ = Dense(2 => 3, tanh)) =
        build_net === VanishAt ? VanishAt(ϕ, x0) : build_net(ϕ; fixed_point = x0)
    for net in (build(x0), build(BigFloat.(x0)))
        ps, st = Lux.setup(StableRNG(0), net)
        for converted in (f32(net), f64(net))
            @test first(converted(states, ps, st)) == first(net(states, ps, st))
            @test all(iszero, first(converted(x0, ps, st)))
        end
    end

    features(x::AbstractMatrix) = vcat(x[2:2, :], sin.(x[1:1, :]))
    net = build(x0, Chain(WrappedFunction(features), Dense(2 => 3, tanh)))
    ps, st = Lux.setup(StableRNG(0), net)
    @test all(iszero, first(net(reshape(x0, :, 1), ps, st)))
end

@testset "Lyapunov-Net with EnzymeForwardDerivative" begin
    disc(derivative) = PhysicsInformedNN(
        additive, GridTraining(1.0); derivative,
        init_params = f64(Lux.initialparameters(StableRNG(0), additive))
    )
    prob = discretize(pde_system, disc(EnzymeForwardDerivative()))
    reference = discretize(pde_system, disc(FiniteDifferenceDerivative()))
    @test prob.f(prob.u0, prob.p) ≈ reference.f(reference.u0, reference.p) rtol = 1.0e-5
    res = Optimization.solve(prob, Adam(0.01); maxiters = 3, wrap = Val(false))
    @test res.objective < prob.f(prob.u0, prob.p)
end

@testset "$LyapunovNet with a feature map of another dimension" for LyapunovNet in (
        AdditiveLyapunovNet, MultiplicativeLyapunovNet,
    )
    m(x) = vcat(x, x .^ 2)
    net = LyapunovNet(Dense(1 => 1); fixed_point = [0.1], dim_m = 2, m)
    ps, st = f64(Lux.setup(StableRNG(0), net))
    @test only(first(net([0.1;;], ps, st))) == 0
    @test only(first(net([1.0;;], ps, st))) > 0
end

@testset "Integer states and fixed points ($T)" for T in (Float32, Float64)
    net = VanishAt(Dense(2 => 3, tanh), [1, 2])
    ps, st = Lux.setup(StableRNG(0), net)
    ps = T === Float64 ? f64(ps) : ps
    y, _ = net([1, 2], ps, st)
    @test y == zeros(3)
    @test eltype(y) == T
end

@testset "Integer states through a feature map" begin
    m = WrappedFunction(x -> Float32.(1.0e8 .* (x ./ 10 .- 0.1)))
    net = VanishAt(m, [1])
    ps, st = Lux.setup(StableRNG(0), net)
    @test first(net([1], ps, st)) == Float32[0]
end

@testset "VanishAt constructor" begin
    dense = Dense(2 => 3)
    @test VanishAt(dense, (0.0, 1.0)) == VanishAt(dense, [0.0, 1.0])
    @test_throws MethodError VanishAt(dense, 0.0)
end

@testset "Moving a problem without collocation data" begin
    spec = NeuralLyapunovSpecification(
        NoAdditionalStructure(), DontCheckNonnegativity(check_fixed_point = true),
        DontCheckDecrease()
    )
    pde_system = NeuralLyapunovPDESystem(
        (x, p, t) -> -x, [-1.0], [1.0], spec; name = :point_conditions
    )
    disc = PhysicsInformedNN(Dense(1 => 1), GridTraining(0.5); init_params = [2.0, 3.0])
    prob = discretize(pde_system, disc)
    moved = NeuralLyapunov.move_to_device(prob, cpu_device())
    @test typeof(moved.p) == typeof(prob.p)
    @test moved.f(moved.u0, moved.p) == prob.f(prob.u0, prob.p) == 9
end

@testset "Structure with the network at two points" begin
    x0 = [0.1]
    structure = NeuralLyapunovStructure(
        (phi, x, x0) -> sum(abs2, phi(x) .- phi(x0)),
        (phi, J, x, dxdt, x0) -> 2 * sum((phi(x) .- phi(x0)) .* (J(x) * dxdt)), 2
    )
    spec = NeuralLyapunovSpecification(
        structure, DontCheckNonnegativity(), AsymptoticStability(; rectifier = identity)
    )
    f(x, p, t) = x .- x0
    pde_system = NeuralLyapunovPDESystem(
        f, [-1.0], [1.0], spec; fixed_point = x0, name = :two_points
    )
    disc = PhysicsInformedNN(Dense(1 => 2, tanh), GridTraining(0.5); init_params = [1.0, 2.0, 0.5, 0.0])
    prob = discretize(pde_system, disc)
    @test isfinite(prob.f(prob.u0, prob.p))
    phi, θ = get_network_and_parameters(prob, prob.u0)
    @test θ.φ1 === θ.φ2
    V, _ = get_numerical_lyapunov_function(phi, θ, structure, f, x0)
    @test V(x0) == 0
    @test V([1.0]) > 0
end

@testset "Invalid arguments" begin
    @test_throws ArgumentError AdditiveLyapunovNet(additive)
    plain = Optimization.OptimizationProblem((u, p) -> sum(abs2, u), [1.0])
    @test_throws ArgumentError get_network_and_parameters(plain, [1.0])
end
