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

@testset "Lyapunov-Net direct precision preservation ($name)" for (name, build_net) in (
        ("AdditiveLyapunovNet", fp -> AdditiveLyapunovNet(NoOpLayer(); dim_ϕ = 1, fixed_point = fp)),
        ("MultiplicativeLyapunovNet", fp -> MultiplicativeLyapunovNet(NoOpLayer(); fixed_point = fp)),
    )
    rng = StableRNG(0)

    fp_big = [BigFloat("0.1"; precision = 128)]
    net_big = build_net(fp_big)
    ps_big, st_big = Lux.setup(rng, net_big)
    @test only(first(net_big(fp_big, ps_big, st_big))) == 0
    @test only(first(net_big([Float64(0.1)], ps_big, st_big))) > 0

    fp_f64 = [0.1]
    net_f64 = build_net(fp_f64)
    ps_f64, st_f64 = Lux.setup(rng, net_f64)
    @test only(first(net_f64(fp_f64, ps_f64, st_f64))) == 0
    @test only(first(net_f64(Float32[0.1], ps_f64, st_f64))) > 0
end
