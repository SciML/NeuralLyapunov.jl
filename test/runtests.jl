using SafeTestsets: @safetestset
using SciMLTesting

run_tests(;
    core = function ()
        @time @safetestset "Package load" begin
            include(joinpath(@__DIR__, "Core", "package_load.jl"))
        end
        @time @safetestset "Damped simple harmonic oscillator" begin
            include(joinpath(@__DIR__, "Core", "damped_sho.jl"))
        end
        @time @safetestset "Damped pendulum" begin
            include(joinpath(@__DIR__, "Core", "damped_pendulum.jl"))
        end
        @time @safetestset "Damped pendulum - AdditiveLyapunovNet structure" begin
            include(joinpath(@__DIR__, "Core", "damped_pendulum_lux.jl"))
        end
        @time @safetestset "Damped pendulum - MultiplicativeLyapunovNet structure" begin
            include(joinpath(@__DIR__, "Core", "damped_pendulum_lux_2.jl"))
        end
        @time @safetestset "Derivative-specified domain bounds" begin
            include(joinpath(@__DIR__, "Core", "derivative_domain_bounds.jl"))
        end
        @time @safetestset "Untraced dynamics" begin
            include(joinpath(@__DIR__, "Core", "untraced_dynamics.jl"))
        end
        return @time @safetestset "Search exponential stability rate" begin
            include(joinpath(@__DIR__, "Core", "search_exponential_stability.jl"))
            @testset "Untraced dynamics with a searched rate" begin
                structure = NonnegativeStructure(1; δ = 0.1)
                spec = NeuralLyapunovSpecification(
                    structure, DontCheckNonnegativity(), SearchExponentialStability(; k0 = 0.2)
                )
                dynamics(x, p, t) = -p[1] .* x
                traced = NeuralLyapunovPDESystem(
                    dynamics, [-1.0], [1.0], spec; p = [1.5], name = :traced
                )
                registered = NeuralLyapunovPDESystem(
                    dynamics, [-1.0], [1.0], spec;
                    p = [1.5], trace_dynamics = false, name = :registered
                )
                chain = Chain(Dense(1, 1))
                ps, st = Lux.setup(StableRNG(1), chain)
                disc = PhysicsInformedNN(
                    [chain], GridTraining(0.5); init_params = [ps], init_states = [st],
                    param_estim = true
                )
                traced_prob = discretize(traced, disc)
                registered_prob = discretize(registered, disc)
                for rate in (0.2, 0.5)
                    θ = copy(traced_prob.u0)
                    θ.p[1] = NeuralLyapunov._inv_softplus(rate)
                    @test registered_prob.f(θ, registered_prob.p) ≈ traced_prob.f(θ, traced_prob.p)
                end
            end
        end
    end,
    groups = Dict(
        "Interface" => function ()
            return @time @safetestset "Generic interface contracts" begin
                include(joinpath(@__DIR__, "Interface", "interfaces.jl"))
            end
        end,
        "Policy_search" => function ()
            @time @safetestset "Policy search - inverted pendulum" begin
                include(joinpath(@__DIR__, "Policy_search", "inverted_pendulum.jl"))
            end
            return @time @safetestset "Policy search - inverted pendulum (ODESystem)" begin
                include(joinpath(@__DIR__, "Policy_search", "inverted_pendulum_ODESystem.jl"))
            end
        end,
        "ROA" => function ()
            return @time @safetestset "Region of attraction estimation" begin
                include(joinpath(@__DIR__, "ROA", "roa_estimation.jl"))
            end
        end,
        "Local_lyapunov" => function ()
            return @time @safetestset "Local Lyapunov function search" begin
                include(joinpath(@__DIR__, "Local_lyapunov", "local_lyapunov.jl"))
            end
        end,
        "Benchmarking" => function ()
            return @time @safetestset "Benchmarking tool" begin
                include(joinpath(@__DIR__, "Benchmarking", "benchmark.jl"))
            end
        end,
        "Unimplemented" => function ()
            return @time @safetestset "Errors for partially-implemented extensions" begin
                include(joinpath(@__DIR__, "Unimplemented", "unimplemented.jl"))
            end
        end,
        "Doctests" => (;
            env = joinpath(@__DIR__, "Doctests"),
            body = function ()
                return @time @safetestset "Doctests" begin
                    include(joinpath(@__DIR__, "Doctests", "doctests.jl"))
                end
            end,
        ),
        "GPU" => (;
            env = joinpath(@__DIR__, "GPU"),
            body = function ()
                @time @safetestset "CUDA test - Damped SHO" begin
                    include(joinpath(@__DIR__, "GPU", "damped_sho_CUDA.jl"))
                end
                @time @safetestset "CUDA test - Inverted Pendulum" begin
                    include(joinpath(@__DIR__, "GPU", "inverted_pendulum_CUDA.jl"))
                end
                return @time @safetestset "Benchmarking tool - CUDA" begin
                    include(joinpath(@__DIR__, "GPU", "benchmark_CUDA.jl"))
                end
            end,
        ),
    ),
    qa = (;
        env = joinpath(@__DIR__, "QA"),
        body = function ()
            return @time @safetestset "Quality Assurance" begin
                include(joinpath(@__DIR__, "QA", "qa.jl"))
            end
        end,
    ),
    all = ["Core", "Interface", "Policy_search", "ROA", "Local_lyapunov", "Benchmarking", "Unimplemented"],
    sublib_env = "NEURALLYAPUNOV_TEST_GROUP",
    lib_dir = joinpath(dirname(@__DIR__), "lib"),
)
