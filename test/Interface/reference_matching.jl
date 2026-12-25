using NeuralLyapunov
using ModelingToolkit
using ModelingToolkitBase: equations
using NeuralLyapunovProblemLibrary: Pendulum
using NeuralPDE
using Lux
using Symbolics
using SciMLBase: ODEFunction, OptimizationProblem
using Test

# Substitute numeric state and network values into a matching residual.
function matching_residual(pde, eq, state_values, net_values)
    replacements = Dict{Any, Any}()
    for (iv, val) in zip(pde.ivs, state_values)
        replacements[iv] = val
    end
    for (dv, val) in zip(pde.dvs, net_values)
        replacements[dv] = val
    end
    residual = Symbolics.substitute(eq.lhs - eq.rhs, replacements)
    return Float64(eval(Symbolics.toexpr(residual)))
end

function default_weight(state, fixed_point, lb, ub)
    scales = max.(fixed_point .- lb, ub .- fixed_point)
    return exp(-sum(abs2, (state .- fixed_point) ./ scales))
end

dynamics = (x, p, t) -> -x
structure = NonnegativeStructure(1; δ = 0.0)
spec = NeuralLyapunovSpecification(
    structure,
    DontCheckNonnegativity(),
    DontCheckDecrease()
)
lb = [-1.0, -1.0]
ub = [1.0, 1.0]
fixed_point = [0.0, 0.0]
V_ref = x -> sum(abs2, x)

@testset "Construction without references is unchanged" begin
    @named baseline = NeuralLyapunovPDESystem(dynamics, lb, ub, spec)
    @test length(equations(baseline)) == 1
    @test isequal(equations(baseline)[1].lhs, equations(baseline)[1].rhs)
end

@testset "Lyapunov reference matching" begin
    @named pde = NeuralLyapunovPDESystem(dynamics, lb, ub, spec; V_ref)
    eqs = equations(pde)
    @test length(eqs) == 1

    sample = [0.5, -0.25]
    φ_val = 0.3
    V_val = φ_val^2
    w = default_weight(sample, fixed_point, lb, ub)
    expected = w * (V_val - V_ref(sample))
    @test matching_residual(pde, eqs[1], sample, [φ_val]) ≈ expected

    # At equilibrium the default weight is 1, so the residual is V - V_ref.
    @test matching_residual(pde, eqs[1], fixed_point, [0.0]) ≈ 0.0
    @test matching_residual(pde, eqs[1], fixed_point, [0.4]) ≈ 0.4^2 - V_ref(fixed_point)
end

@testset "Custom reference weight" begin
    weight = x -> 2.0
    @named pde = NeuralLyapunovPDESystem(
        dynamics, lb, ub, spec; V_ref, reference_weight = weight
    )
    sample = [0.5, -0.25]
    φ_val = 0.3
    expected = 2.0 * (φ_val^2 - V_ref(sample))
    @test matching_residual(pde, equations(pde)[1], sample, [φ_val]) ≈ expected
end

@testset "Quadratic Lyapunov reference traces symbolically" begin
    V_quad, _ = get_quadratic_lyapunov_function(dynamics; fixed_point)
    @named pde = NeuralLyapunovPDESystem(dynamics, lb, ub, spec; V_ref = V_quad)
    sample = [0.5, -0.25]
    φ_val = 0.3
    # For ẋ = -x and Q = I, the Lyapunov equation gives P = I/2, so V(x) = ||x||² / 2.
    V_ref_val = sum(abs2, sample) / 2
    w = default_weight(sample, fixed_point, lb, ub)
    expected = w * (φ_val^2 - V_ref_val)
    @test matching_residual(pde, equations(pde)[1], sample, [φ_val]) ≈ expected
end

@testset "Policy reference matching" begin
    open_loop = (x, u, p, t) -> u
    control_structure = add_policy_search(structure, 1)
    control_spec = NeuralLyapunovSpecification(
        control_structure,
        DontCheckNonnegativity(),
        DontCheckDecrease()
    )
    policy_ref = x -> -x
    lb1 = [-1.0]
    ub1 = [1.0]
    x0 = [0.0]
    @named pde = NeuralLyapunovPDESystem(
        open_loop, lb1, ub1, control_spec; policy_ref, fixed_point = x0
    )
    eqs = equations(pde)
    @test length(eqs) == 1

    sample = [0.4]
    φV = 0.2
    φu = -0.1
    w = default_weight(sample, x0, lb1, ub1)
    expected = w * (φu - (-sample[1]))
    @test matching_residual(pde, eqs[1], sample, [φV, φu]) ≈ expected
end

@testset "Reference matching errors" begin
    @test_throws ArgumentError NeuralLyapunovPDESystem(
        dynamics, lb, ub, spec; policy_ref = x -> -x, name = :bad_policy
    )
    @test_throws ArgumentError NeuralLyapunovPDESystem(
        dynamics, lb, ub, spec; reference_weight = x -> 1.0, name = :bad_weight
    )

    open_loop = (x, u, p, t) -> u
    control_structure = add_policy_search(structure, 1)
    control_spec = NeuralLyapunovSpecification(
        control_structure,
        DontCheckNonnegativity(),
        DontCheckDecrease()
    )
    @test_throws ArgumentError NeuralLyapunovPDESystem(
        open_loop,
        [-1.0],
        [1.0],
        control_spec;
        policy_ref = x -> [-x[1], x[1]],
        name = :bad_dim
    )
end

@testset "ODEFunction forwards reference keywords" begin
    odef = ODEFunction(dynamics)
    @named pde = NeuralLyapunovPDESystem(odef, lb, ub, spec; V_ref)
    @test length(equations(pde)) == 1
    sample = [0.5, -0.25]
    φ_val = 0.3
    w = default_weight(sample, fixed_point, lb, ub)
    expected = w * (φ_val^2 - V_ref(sample))
    @test matching_residual(pde, equations(pde)[1], sample, [φ_val]) ≈ expected
end

@testset "System domain bounds feed the default weight" begin
    @mtkcompile damped_pendulum = Pendulum(; driven = false, defaults = [0.5, 1.0])
    θ, ω = unknowns(damped_pendulum)
    bounds = [ω ∈ (-10.0, 10.0), θ ∈ (-π, π)]
    pendulum_spec = NeuralLyapunovSpecification(
        PositiveSemiDefiniteStructure(1),
        DontCheckNonnegativity(),
        DontCheckDecrease()
    )
    V_ref_pendulum = x -> sum(abs2, x)
    @named pde = NeuralLyapunovPDESystem(
        damped_pendulum, bounds, pendulum_spec; V_ref = V_ref_pendulum
    )
    eqs = equations(pde)
    @test length(eqs) == 1

    # Default PositiveSemiDefiniteStructure: V(x) = (1 + ||φ(x)||²) log(1 + ||x - x0||²).
    sample_θω = [0.3, -0.4]
    φ_val = 0.5
    # State order follows unknowns(dynamics) = (θ, ω), not the order of `bounds`.
    x0 = [0.0, 0.0]
    lb_sys = [-π, -10.0]
    ub_sys = [π, 10.0]
    V_val = (1 + φ_val^2) * log(1 + sum(abs2, sample_θω))
    w = default_weight(sample_θω, x0, lb_sys, ub_sys)
    expected = w * (V_val - V_ref_pendulum(sample_θω))
    # Match independent-variable order of the constructed PDESystem.
    iv_syms = Symbol.(Symbolics.unwrap.(pde.ivs))
    ordered_sample = [iv_syms[i] == :θ ? sample_θω[1] : sample_θω[2] for i in 1:2]
    @test matching_residual(pde, eqs[1], ordered_sample, [φ_val]) ≈ expected
end

@testset "Heterogeneous System bounds keep every bound value" begin
    @mtkcompile damped_pendulum = Pendulum(; driven = false, defaults = [0.5, 1.0])
    θ, ω = unknowns(damped_pendulum)
    pendulum_spec = NeuralLyapunovSpecification(
        PositiveSemiDefiniteStructure(1),
        DontCheckNonnegativity(),
        DontCheckDecrease()
    )
    V_ref_pendulum = x -> sum(abs2, x)
    sample_θω = [0.3, -0.4]
    φ_val = 0.5
    V_val = (1 + φ_val^2) * log(1 + sum(abs2, sample_θω))
    iv_order(pde) = Symbol.(Symbolics.unwrap.(pde.ivs))

    # Integer bounds first, then non-integer ones: the bound type must not narrow to Int.
    int_first = [θ ∈ (-3, 3), ω ∈ (-10.5, 10.5)]
    @named pde_int = NeuralLyapunovPDESystem(
        damped_pendulum, int_first, pendulum_spec; V_ref = V_ref_pendulum
    )
    w = default_weight(sample_θω, [0.0, 0.0], [-3.0, -10.5], [3.0, 10.5])
    expected = w * (V_val - V_ref_pendulum(sample_θω))
    ordered = [iv_order(pde_int)[i] == :θ ? sample_θω[1] : sample_θω[2] for i in 1:2]
    @test matching_residual(pde_int, equations(pde_int)[1], ordered, [φ_val]) ≈ expected

    # Mixed Float64 and BigFloat bounds: the BigFloat values must survive unrounded.
    big_ub = big"3.14159265358979323846264338327950288419716939937510582097494459"
    mixed = [θ ∈ (-1.0, 1.0), ω ∈ (-big_ub, big_ub)]
    lb_big, ub_big = NeuralLyapunov._domain_bounds_for_state(
        [θ, ω], map(d -> d.variables ∈ d.domain, mixed)
    )
    @test eltype(lb_big) == BigFloat
    @test lb_big == [big(-1.0), -big_ub]
    @test ub_big == [big(1.0), big_ub]
end

@testset "Policy reference shapes" begin
    open_loop = (x, u, p, t) -> u
    control_structure = add_policy_search(structure, 2)
    control_spec = NeuralLyapunovSpecification(
        control_structure,
        DontCheckNonnegativity(),
        DontCheckDecrease()
    )
    lb2 = [-1.0, -1.0]
    ub2 = [1.0, 1.0]
    x0 = [0.0, 0.0]
    sample = [0.4, -0.3]
    φV = 0.2
    φu = [-0.1, 0.25]
    w = default_weight(sample, x0, lb2, ub2)

    @named pde = NeuralLyapunovPDESystem(
        open_loop, lb2, ub2, control_spec;
        policy_ref = x -> [2 * x[1], 3 * x[2]], fixed_point = x0
    )
    eqs = equations(pde)
    @test length(eqs) == 2
    expected = [w * (φu[1] - 2 * sample[1]), w * (φu[2] - 3 * sample[2])]
    for k in 1:2
        @test matching_residual(pde, eqs[k], sample, [φV, φu...]) ≈ expected[k]
    end

    @named pde_tuple = NeuralLyapunovPDESystem(
        open_loop, lb2, ub2, control_spec;
        policy_ref = x -> (2 * x[1], 3 * x[2]), fixed_point = x0
    )
    for k in 1:2
        @test matching_residual(
            pde_tuple, equations(pde_tuple)[k], sample, [φV, φu...]
        ) ≈ expected[k]
    end

    @test_throws ArgumentError NeuralLyapunovPDESystem(
        open_loop, lb2, ub2, control_spec;
        policy_ref = x -> [2 * x[1] 3 * x[2]], fixed_point = x0, name = :row_matrix
    )
    @test_throws ArgumentError NeuralLyapunovPDESystem(
        open_loop, lb2, ub2, control_spec;
        policy_ref = x -> [2 * x[1], 3 * x[2]][:, :], fixed_point = x0, name = :col_matrix
    )
end

@testset "NeuralPDE discretizes a reference-matching system" begin
    @named pde = NeuralLyapunovPDESystem(dynamics, lb, ub, spec; V_ref)
    chain = Lux.Chain(Lux.Dense(2, 4, tanh), Lux.Dense(4, 1))
    discretization = PhysicsInformedNN(chain, QuasiRandomTraining(16))
    prob = discretize(pde, discretization)
    @test prob isa OptimizationProblem
end
