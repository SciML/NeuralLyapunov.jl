using ADTypes: AutoZygote
using ForwardDiff: gradient, hessian
using Lux: Chain, Dense, WrappedFunction, f64, initialparameters
using MLDataDevices: get_device
using NeuralLyapunov
using NeuralPDE: GridTraining, PhysicsInformedNN, StochasticTraining, discretize, pinn_metadata
using SymbolicIndexingInterface: getp
using OptimizationOptimisers: Adam
using SciMLBase: solve
using StableRNGs: StableRNG
using Test

function device_network(f, structure, chain, weights, device)
    spec = NeuralLyapunovSpecification(
        structure, DontCheckNonnegativity(), AsymptoticStability()
    )
    pde = NeuralLyapunovPDESystem(
        f, [-2.0, -2.0], [2.0, 2.0], spec;
        state_syms = [:angle, :velocity], name = :device_evaluation
    )
    disc = PhysicsInformedNN(chain, GridTraining(1.0); init_params = vec(weights))
    prob = discretize(pde, disc)
    phi, params = get_network_and_parameters(prob, prob.u0)
    return phi, map(device, params)
end

function test_mixed_device_evaluation(device, on_device)
    return @testset "Mixed host and device weights" begin
        dynamics(x, p, t) = -x
        structure = NonnegativeStructure(2)
        chains = [Dense(2 => 1; use_bias = false) for _ in 1:2]
        weights = [(; weight = [2.0 0.0]), (; weight = [3.0 0.0])]
        phi, device_params = device_network(dynamics, structure, chains, weights, device)
        params = (; device_params.φ1, φ2 = Array(device_params.φ2))
        @test on_device(params.φ1)
        @test params.φ2 isa Array

        J_net = (phi, θ, x) -> [2.0 0.0; 3.0 0.0]
        states = [1.0 2.0; 0.0 0.5]
        for kwargs in ((;), (; use_V̇_structure = true), (; use_V̇_structure = true, J_net))
            V, V̇ = get_numerical_lyapunov_function(
                phi, params, structure, dynamics, zeros(2); kwargs...
            )
            @test vec(V(states)) ≈ 13 .* abs2.(states[1, :])
            @test vec(V̇(states)) ≈ -26 .* abs2.(states[1, :])
        end
    end
end

function test_device_evaluation(device, on_device)
    test_mixed_device_evaluation(device, on_device)
    fixed_point = zeros(2)
    states = [-1.0 0.0 0.5 1.0; 0.25 0.0 -0.5 1.0]

    @testset "Damped harmonic oscillator with device parameters" begin
        sho(x, p, t) = [x[2], -x[1] - x[2]]
        structure = NonnegativeStructure(2)
        phi, params = device_network(
            sho, structure, Dense(2 => 2; use_bias = false), [1.0 0.0; 0.0 1.0], device
        )
        @test all(on_device, values(params))
        @test on_device(phi[1](states, params.φ1))
        output = phi[1](view(states, :, 1:2), params.φ1)
        @test on_device(output)
        @test Array(output) == states[1:1, 1:2]
        @test Array(phi[1](device(states), params.φ1)) == states[1:1, :]
        # Host parameters evaluate device inputs on the host
        host_params = Array(params.φ1)
        @test phi[1](device(states), host_params) == states[1:1, :]
        # `get_device` finds no device for a lazy array
        lazy = transpose(reshape(-1.0:0.5:0.5, 2, 2))
        @test get_device(lazy) === nothing
        @test Array(phi[1](lazy, params.φ1)) == lazy[1:1, :]

        # A single network keeps its output on the device; a vector of networks does not
        V, _ = get_numerical_lyapunov_function(
            phi[1], params.φ1, NoAdditionalStructure(), sho, fixed_point
        )
        @test on_device(V(states))
        @test Array(V(states)) == states[1:1, :]
        V, _ = get_numerical_lyapunov_function(
            phi[1:1], params, NoAdditionalStructure(), sho, fixed_point
        )
        @test V(states) isa Array

        for use_V̇_structure in (false, true)
            V, V̇ = get_numerical_lyapunov_function(
                phi, params, structure, sho, fixed_point; use_V̇_structure
            )
            @test vec(V(states)) ≈ vec(sum(abs2, states; dims = 1))
            @test vec(V̇(states)) ≈ -2 .* abs2.(states[2, :])
            @test V(fixed_point) == V̇(fixed_point) == 0
            @test gradient(V̇, fixed_point) == zeros(2)
            @test hessian(V̇, fixed_point) ≈ [0.0 0.0; 0.0 -4.0]
        end

    end

    return @testset "Inverted pendulum policy with device parameters" begin
        pendulum(x, u, p, t) = [x[2], sin(x[1]) + only(u)]
        function periodic_features(x)
            angle = x[1:1, :]
            return vcat(sin.(angle), 1 .- cos.(angle), x[2:2, :])
        end
        chain = Chain(WrappedFunction(periodic_features), Dense(3 => 4; use_bias = false))
        structure = add_policy_search(NonnegativeStructure(3), 1)
        weights = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0; -2.0 0.0 -1.0]
        phi, params = device_network(pendulum, structure, chain, weights, device)
        @test all(on_device, values(params))
        @test on_device(phi[4](states, params.φ4))

        periodic_states = states .+ [2π, 0.0]
        policy = get_policy(phi, params, structure; fixed_point)
        closed_loop(x, p, t) = pendulum(x, policy(x), p, t)
        @test vec(policy(states)) ≈ -2 .* sin.(states[1, :]) .- states[2, :]
        @test policy(periodic_states) ≈ policy(states)
        @test closed_loop(fixed_point, nothing, 0.0) == zeros(2)

        controlled = get_numerical_lyapunov_function(
            phi, params, structure, pendulum, fixed_point
        )
        structured = get_numerical_lyapunov_function(
            phi[1:3], params, NonnegativeStructure(3), closed_loop, fixed_point;
            use_V̇_structure = true
        )
        for (V, V̇) in (controlled, structured)
            @test vec(V(states)) ≈ 2 .* (1 .- cos.(states[1, :])) .+ abs2.(states[2, :])
            @test V(periodic_states) ≈ V(states)
            @test vec(V̇(states)) ≈ -2 .* abs2.(states[2, :])
            @test V(fixed_point) == V̇(fixed_point) == 0
            @test gradient(V, fixed_point) == gradient(V̇, fixed_point) == zeros(2)
            @test hessian(V, fixed_point) ≈ [2.0 0.0; 0.0 2.0]
            @test hessian(V̇, fixed_point) ≈ [0.0 0.0; 0.0 -4.0]
        end
    end
end

function test_float64_training(device, on_device)
    return @testset "Float64 training on the device" begin
        fixed_point = [0.1, 0.0]
        chain = AdditiveLyapunovNet(Dense(2 => 3, tanh); dim_ϕ = 3, fixed_point)
        spec = NeuralLyapunovSpecification(
            NoAdditionalStructure(), DontCheckNonnegativity(),
            AsymptoticStability(; rectifier = identity)
        )
        pde = NeuralLyapunovPDESystem(
            (x, p, t) -> x .- fixed_point, [-2.0, -2.0], [2.0, 2.0], spec;
            fixed_point, name = :float64_training
        )
        disc = PhysicsInformedNN(
            chain, StochasticTraining(16); init_params = f64(initialparameters(StableRNG(0), chain))
        )
        host = discretize(pde, disc; adtype = AutoZygote())
        prob = NeuralLyapunov.move_to_device(host, get_device(device(host.u0)))
        @test on_device(prob.u0)
        @test Array(prob.u0) == host.u0
        for block in pinn_metadata(prob).blocks, sym in (block.xs, block.w)
            sym === nothing && continue
            data = getp(prob, sym)(prob)
            @test on_device(data)
            @test eltype(data) == Float64
            @test Array(data) == getp(host, sym)(host)
        end
        # Float32 collocation points would change the loss by a relative 1e-8 or more; the
        # device sums in another order
        @test host.f(host.u0, host.p) > 0
        @test prob.f(prob.u0, prob.p) ≈ host.f(host.u0, host.p) rtol = 1.0e-10

        # Inspect the final training step. Best-loss selection can return the initial
        # weights when iterations evaluate different collocation batches.
        res = solve(prob, Adam(0.01); maxiters = 2, save_best = false, wrap = Val(false))
        phi, params = get_network_and_parameters(prob, res)
        @test eltype(params.φ1) == Float64
        @test Array(params.φ1) != host.u0
        @test Array(phi[1](device(fixed_point), params.φ1)) == [0.0]
    end
end
