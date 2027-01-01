using NeuralLyapunov, Optimization, Test
using OptimizationOptimisers: Adam
using NeuralLyapunov: NeuralLyapunovBenchmarkLogger, LossLoggingCallback, start_pass!,
    log_iteration!, with_training_callback

loss(u, p = nothing) = sum(abs2, u)
grad!(g, u, p = nothing) = (g .= 2 .* u)
prob = OptimizationProblem(OptimizationFunction(loss; grad = grad!), [1.0])

# Two Adam passes with the default `save_best = true`, which repeats the callback for the
# final iteration of each pass
function train(log_frequency)
    logger = NeuralLyapunovBenchmarkLogger()
    log_loss = LossLoggingCallback(logger, log_frequency)
    seen = Tuple{Int, Float64}[]
    p = prob
    for _ in 1:2
        start_pass!(log_loss)
        callback = (state, l) -> (push!(seen, (state.iter, l)); log_loss(state, l))
        sol = solve(p, Adam(0.1); maxiters = 2, callback)
        p = remake(p; u0 = sol.u)
    end
    return logger, seen
end

@testset "Loss logging follows solver iterations" begin
    logger, seen = train(1)
    @test first.(seen) == [1, 2, 2, 1, 2, 2]
    @test logger.iterations == 1:4
    @test logger.losses == last.(seen[[1, 2, 4, 5]])

    logger, _ = train(2)
    @test logger.iterations == [2, 4]
end

@testset "Solvers that pass $name log by callback count" for (name, state) in (
        "iteration zero" => (; iter = 0), "the optimization variables" => [1.0],
    )
    logger = NeuralLyapunovBenchmarkLogger()
    log_loss = LossLoggingCallback(logger, 2)
    for _ in 1:2
        start_pass!(log_loss)
        @test all(log_iteration!(log_loss, state, 1.0) for _ in 1:5)
    end
    @test logger.iterations == 0:2:8
end

@testset "Iterations continue over mixed passes ($(first.(passes)))" for (passes, expected) in (
        # Iterations that each pass reports, and the iterations recorded
        [:counts => [0, 0, 0], :iterates => [1, 2, 3, 3]] => 0:5,
        [:iterates => [1, 2, 3, 3], :counts => [0, 0, 0]] => 1:6,
        [:converged => [0], :iterates => [1, 2, 2]] => 0:2,
        [:iterates => [1, 2, 2], :starts_at_zero => [0, 1, 2]] => 1:5,
    )
    logger = NeuralLyapunovBenchmarkLogger()
    log_loss = LossLoggingCallback(logger, 1)
    for (_, iters) in passes
        start_pass!(log_loss)
        foreach(iter -> log_loss((; iter), 1.0), iters)
    end
    @test logger.iterations == expected
end

@testset "Training callback" for optimization_args in (
        (; maxiters = 5), [:maxiters => 5], Dict(:maxiters => 5),
    )
    logged_at_callback = Int[]
    logger = NeuralLyapunovBenchmarkLogger()
    user_callback = (state, l) -> (push!(logged_at_callback, last(logger.iterations)); state.iter == 3)
    log_loss = LossLoggingCallback(logger, 1)
    args = with_training_callback(
        (; optimization_args..., callback = user_callback), log_loss
    )
    @test args[:maxiters] == 5
    @test [args[:callback]((; iter), 1.0) for iter in (1, 2, 2, 3)] == [false, false, false, true]
    @test logged_at_callback == [1, 2, 2, 3]
    @test logger.iterations == 1:3

    args = with_training_callback(optimization_args, log_loss)
    @test args[:callback]((; iter = 4), 1.0) === false
    @test logger.iterations == 1:4
end
