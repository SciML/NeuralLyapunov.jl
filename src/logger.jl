"""

    NeuralLyapunovBenchmarkLogger(losses, iterations)

A simple logger for the (full weighted) training loss of [`benchmark`](@ref), which records
the loss in it from an Optimization.jl callback.

# Fields
  - `losses::Vector{<:Real}`: A vector to store the loss values.
  - `iterations::Vector{<:Integer}`: A vector to store the corresponding iteration numbers.

# Constructors
  - `NeuralLyapunovBenchmarkLogger{T1, T2}() where {T1<:Real, T2<:Integer}`: Creates an
    empty logger with specified types for losses and iterations.
  - `NeuralLyapunovBenchmarkLogger{T}() where {T}`: Creates an empty logger with specified
    type for losses and `Int64` for iterations.
  - `NeuralLyapunovBenchmarkLogger()`: Creates an empty logger with `Float64` for losses and
    `Int64` for iterations.
"""
struct NeuralLyapunovBenchmarkLogger{T1 <: Real, T2 <: Integer}
    losses::Vector{T1}
    iterations::Vector{T2}
end

function NeuralLyapunovBenchmarkLogger{T1, T2}() where {T1, T2}
    return NeuralLyapunovBenchmarkLogger{T1, T2}(T1[], T2[])
end
NeuralLyapunovBenchmarkLogger{T}() where {T} = NeuralLyapunovBenchmarkLogger{T, Int64}()
NeuralLyapunovBenchmarkLogger() = NeuralLyapunovBenchmarkLogger{Float64}()

function log_loss!(logger::NeuralLyapunovBenchmarkLogger, loss::Real, iteration::Integer)
    push!(logger.losses, loss)
    push!(logger.iterations, iteration)
    return nothing
end

"""
    LossLoggingCallback(logger, log_frequency)

Optimization.jl callback that records the training loss in `logger` whenever the training
iteration is a multiple of `log_frequency`.

The training iteration is the solver's own iteration counter (`state.iter`), continued from
the last iteration of earlier optimization passes; call `start_pass!` before each `solve` so
that training with several optimizers in sequence produces one continuous loss history. A
later pass that starts with iteration `0` (e.g., from Optim.jl) gets the next iteration for
it. Repeated callbacks for an iteration that has already been seen (e.g., the final callback
that OptimizationOptimisers issues with `save_best = true`) are ignored.

Some solvers (e.g., NLopt) leave `state.iter` at `0`, and some (e.g., OptimizationODE) pass
the optimization variables in place of a state. Their callbacks are counted instead.
"""
mutable struct LossLoggingCallback{L <: NeuralLyapunovBenchmarkLogger}
    logger::L
    log_frequency::Int
    pass_offset::Union{Nothing, Int}
    uncounted_calls::Int
    last_iteration::Int
end

function LossLoggingCallback(logger, log_frequency)
    return LossLoggingCallback(logger, log_frequency, nothing, 0, -1)
end

"""
    start_pass!(cb::LossLoggingCallback)

Mark the start of a new optimization pass: iterations reported by the next `solve` are
counted after the last iteration of the previous pass.
"""
function start_pass!(cb::LossLoggingCallback)
    cb.pass_offset = nothing
    cb.uncounted_calls = 0
    return cb
end

function (cb::LossLoggingCallback)(state, loss)
    log_iteration!(cb, state, loss)
    return false
end

"""
    log_iteration!(cb::LossLoggingCallback, state, loss)

Record `loss` as described in `LossLoggingCallback` and return whether `state` may be followed
by evaluations of the loss in a new iteration, which is not so for the repeated final callback.
"""
function log_iteration!(cb::LossLoggingCallback, state, loss)
    pass_iteration = something(_state_property(state, :iter), 0)
    uncounted = iszero(pass_iteration)
    if uncounted
        pass_iteration = cb.uncounted_calls
        cb.uncounted_calls += 1
    end
    if cb.pass_offset === nothing
        # The first iteration of a pass follows `last_iteration`, whether it is `0` or `1`
        cb.pass_offset = uncounted ? cb.last_iteration + 1 : max(cb.last_iteration, 0)
    end
    iteration = cb.pass_offset + pass_iteration
    iteration > cb.last_iteration || return uncounted
    cb.last_iteration = iteration
    if iteration % cb.log_frequency == 0
        log_loss!(cb.logger, loss, iteration)
    end
    return true
end

_state_property(state, name) = hasproperty(state, name) ? getproperty(state, name) : nothing

"""
    with_training_callback(optimization_args, log_loss, redraw!)

Return `optimization_args` with its `callback` replaced by one that logs the loss with
`log_loss::LossLoggingCallback`, then calls any user-supplied `callback`, and finally calls
`redraw!(state)` to draw new collocation points. Points are redrawn once per iteration, and
not after the user's callback stops the solve, so that callback sees the points at which
`loss` was evaluated. The exception is the repeated final callback that OptimizationOptimisers
issues with `save_best = true`: it reports the best loss, from an earlier set of points.
"""
function with_training_callback(optimization_args, log_loss, redraw!)
    args = Dict{Symbol, Any}(pairs((; optimization_args...)))
    user_callback = pop!(args, :callback, Returns(false))
    args[:callback] = function (state, loss, rest...)
        new_iteration = log_iteration!(log_loss, state, loss)
        stop = user_callback(state, loss, rest...)
        new_iteration && stop !== true && redraw!(state)
        return stop
    end
    return args
end
