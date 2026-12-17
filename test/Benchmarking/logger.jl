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

@testset "Solvers without an iteration counter log by callback count" begin
    logger = NeuralLyapunovBenchmarkLogger()
    log_loss = LossLoggingCallback(logger, 2)
    for pass in 1:2
        start_pass!(log_loss)
        # The first callback of a later pass reports the final iterate of the previous one
        @test [log_iteration!(log_loss, (; iter = 0), 1.0) for _ in 1:5] ==
            [pass == 1, true, true, true, true]
    end
    @test logger.iterations == 0:2:8
end

@testset "Training callback" for optimization_args in (
        (; maxiters = 5), [:maxiters => 5], Dict(:maxiters => 5),
    )
    events = Symbol[]
    user_callback = (state, l) -> (push!(events, :user); state.iter == 3)
    redraw!(state) = push!(events, :redraw)
    log_loss = LossLoggingCallback(NeuralLyapunovBenchmarkLogger(), 1)
    args = with_training_callback(
        (; optimization_args..., callback = user_callback), log_loss, redraw!
    )
    @test args[:maxiters] == 5
    @test [args[:callback]((; iter), 1.0) for iter in (1, 2, 2, 3)] == [false, false, false, true]
    @test events == [:user, :redraw, :user, :redraw, :user, :user]

    args = with_training_callback(optimization_args, log_loss, redraw!)
    @test args[:callback]((; iter = 4), 1.0) === false
    @test last(events) === :redraw
end
