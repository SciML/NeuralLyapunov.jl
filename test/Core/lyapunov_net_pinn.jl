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
        ("AdditiveLyapunovNet", x0 -> AdditiveLyapunovNet(NoOpLayer(); dim_ϕ = 1, fixed_point = x0)),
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
