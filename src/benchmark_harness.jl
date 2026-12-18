"""
    benchmark(dynamics, bounds, spec, chain, strategy, opt; <keyword_arguments>)
    benchmark(dynamics, lb, ub, spec, chain, strategy, opt; <keyword_arguments>)

Evaluate the specified neural Lyapunov method on the given system. Return a `NamedTuple`
containing the confusion matrix, optimization time, and other metrics listed below.

Train a neural Lyapunov function as specified, then discretize the domain using the provided
sampling algorithm and use the neural Lyapunov function to and the provided `classifier` to
predict whether grid points are in the region of attraction of the provided `fixed_point`.
Finally, simulate the system from each grid point and check if the trajectories reach the
fixed point. Return a confusion matrix for the neural Lyapunov classifier using the results
of the simulated trajectories as ground truth. Additionally return the time it took for the
optimization to run.

To train with multiple solvers, users should supply a vector of optimizers in `opt`. The
first optimizer will be used, then the problem will be remade with the result of the first
optimization as the initial guess. Then, the second optimizer will be used, and so on.
Supplying one set of arguments in `optimization_args` (a vector of `Pair`s or a `NamedTuple`)
will use the same arguments for each optimization pass, and supplying a vector of such sets
will use potentially different arguments for each optimization pass; it must have one set for
each optimizer.

To train on a GPU, supply an `init_params` stored on the GPU. The returned parameters `θ` are
on the CPU either way. Where the evaluation simulations run is chosen separately, with
`ensemble_alg` (e.g.,
[`EnsembleGPUArray`](https://docs.sciml.ai/DiffEqGPU/stable/manual/ensemblegpuarray/)).

When `init_params` is not provided, it is generated using `Lux.initialparameters`. In that
case, the type of any floating point parameters is inferred from `simulation_time`, the system parameters, and the
bounds, in that order. If any of those are not floats (e.g., integers), the next is
considered. If none are floats, `Float64` is used. This inference is important, since
simulation fails when the output type of the dynamics differs from the type of the state
divided by the type of `simulation_time`. For this reason, the `simulation_time` passed into
the ODE solver is converted to the same type as the network parameters (whether supplied by
the user or generated automatically).

# Positional Arguments
  - `dynamics`: the dynamical system being analyzed, represented as a `System` or the
    function `f` such that `ẋ = f(x[, u], p, t)`; either way, the ODE should not depend on
    time and only `t = 0.0` will be used. (For an example of when `f` would have a `u`
    argument, see [`add_policy_search`](@ref).) If `dynamics isa System`, call
    `mtkcompile(dynamics)` before `benchmark`, or
    `mtkcompile(dynamics; inputs = ..., split = false)` if the system has unbound inputs.
  - `bounds`: an array of domains, defining the training domain by bounding the states (and
    derivatives, when applicable) of `dynamics`; only used when `dynamics isa
    System`, otherwise use `lb` and `ub`.
  - `lb` and `ub`: the training domain will be ``[lb_1, ub_1]×[lb_2, ub_2]×...``; not used
    when `dynamics isa System`, then use `bounds`.
  - `spec`: a [`NeuralLyapunovSpecification`](@ref) defining the Lyapunov function
    structure, as well as the minimization and decrease conditions.
  - `chain`: a vector of Lux chains with a d-dimensional input and a 1-dimensional output
    corresponding to each of the dependent variables, where d is the length of `bounds` or
    `lb` and `ub`, or a single Lux chain with one output per dependent variable. Note that
    this specification respects the order of the dependent variables as specified in the
    PDESystem. Chains must not have layer state. Convert Flux chains with
    `Lux.FromFluxAdaptor` first.
  - `strategy`: determines which training strategy will be used. See the NeuralPDE Training
    Strategy documentation for more details. `QuadratureTraining` needs a fixed-node rule,
    e.g., `QuadratureTraining(; quadrature_alg = GaussLegendre(n = 30))` with `GaussLegendre`
    from Integrals.jl.
  - `opt`: optimizer to use in training the neural Lyapunov function.

# Keyword Arguments
  - `n`: number of samples used for evaluating the neural Lyapunov classifier.
  - `sample_alg`: sampling algorithm used for generating the evaluation data; defaults to
    `LatinHypercubeSample(rng)`; see the
    [QuasiMonteCarlo.jl docs](https://docs.sciml.ai/QuasiMonteCarlo/stable/samplers/) for
    more information.
  - `classifier`: function of ``V(x)``, ``V̇(x)``, and ``x`` that predicts whether ``x`` is
    in the region of attraction; when constructing the confusion matrix, a point is
    predicted to be in the region of attraction if `classifier` or `endpoint_check` returns
    `true`; defaults to `(V, V̇, x) -> V̇ < 0`.
  - `fixed_point`: the equilibrium being analyzed; defaults to the origin.
  - `p`: the values of the parameters of the dynamical system being analyzed; defaults to
    `SciMLBase.NullParameters()`; not used when `dynamics isa System`, then use the
    default parameter values of `dynamics`.
  - `state_syms`: an array of the `Symbol` representing each state; not used when `dynamics
    isa System` (in that case, the symbols from `dynamics` are used); if `dynamics` is an
    `ODEFunction` or an `ODEInputFunction`, the symbols stored there are used, unless
    overridden here; if not provided here and cannot be inferred, `[:x1, :x2, ...]` will be
    used.
  - `parameter_syms`: an array of the `Symbol` representing each parameter; not used when
    `dynamics isa System` (in that case, the symbols from `dynamics` are used); if
    `dynamics` is an `ODEFunction` or an `ODEInputFunction`, the symbols stored there are
    used, unless overridden here; if not provided here and cannot be inferred,
    `[:p1, :p2, ...]` will be used.
  - `optimization_args`: arguments to be passed into the optimization solver, as a vector of
    `Pair`s or a `NamedTuple`. For more information, see the
    [Optimization.jl docs](https://docs.sciml.ai/Optimization/stable/API/solve/).
  - `log_frequency`: frequency (in iterations) at which to log the training loss; defaults
    to `50`. For optimizers with `SciMLBase.allowscallback(opt) == true`, the loss is
    recorded by an Optimization.jl callback, which then calls any `callback` supplied in
    `optimization_args` and draws new collocation points with `NeuralPDE.resample!` (a no-op
    for training strategies that do not resample). Other optimizers train on one fixed set
    of collocation points.
  - `simulation_time`: simulation end time for checking if trajectory from a point reaches
    equilibrium
  - `ode_solver`: differential equation solver used in simulating the system for evaluation.
    For more information, see the
    [DifferentialEquations.jl docs](https://docs.sciml.ai/DiffEqDocs/stable/solvers/ode_solve/).
  - `ode_solver_args`: arguments to be passed into the differential equation solver. For
    more information, see the
    [DifferentialEquations.jl docs](https://docs.sciml.ai/DiffEqDocs/stable/basics/common_solver_opts/).
  - `ensemble_alg`: controls how the evaluation simulations are handled; defaults to
    `EnsembleDistributed()`, which uses `pmap` internally; see the
    [DifferentialEquations.jl docs](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/)
    for more information.
  - `endpoint_check`: function of the endpoint of a simulation that returns `true` when the
    endpoint is approximately the fixed point and `false` otherwise; defaults to
    `(x) -> ≈(x, fixed_point; atol=atol)`.
  - `atol`: absolute tolerance used in the default value for `endpoint_check`.
  - `init_params`: initial parameters for the neural network; training runs on the device
    they are stored on. The `θ` returned by an earlier `benchmark` of the same `chain` can be
    used to continue training. Defaults to `nothing`, in which case the initial parameters are
    generated on the CPU using `Lux.initialparameters` and `rng`.
  - `adtype`: automatic differentiation backend for the training loss, passed to
    `NeuralPDE.discretize`; defaults to `nothing`, which uses `AutoZygote()` when training
    on an accelerator and NeuralPDE's default on the CPU.
  - `rng`: random number generator used to generate initial parameters, as well as in the
    default sampling algorithm; defaults to a `StableRNG` with seed `0`.

# Output Fields
  - `confusion_matrix`: confusion matrix of the neural Lyapunov classifier.
  - `data`: a `DataFrame` containing the following columns:
    - "Initial State": initial state of the simulation, split into separate columns for each
      state variable.
    - "Final State": end state of the simulation, split into separate columns for each state
      variable.
    - "V": value of the Lyapunov function at the initial state.
    - "dVdt": value of the Lyapunov decrease function at the initial state.
    - "Predicted in RoA": whether `classifier` predicted that the initial state is in the
      region of attraction.
    - "Actually in RoA": whether the endpoint of the simulation is approximately equal to
      `fixed_point` (as determined by `endpoint_check`).
    - "Classification": classification of each point, either "TP" (true positive),
      "TN" (true negative), "FP" (false positive), or "FN" (false negative).
  - `training_time`: time taken to train the neural Lyapunov function (in seconds).
  - `evaluation_time`: time taken to run the evaluation simulations (in seconds).
  - `θ`: the parameters of the neural Lyapunov function, as returned by
    [`get_network_and_parameters`](@ref).
  - `phi`: the neural network, as a `Vector` with one entry per neural network output (to
    be used with [`get_numerical_lyapunov_function`](@ref)), as returned by
    [`get_network_and_parameters`](@ref).
  - `V`: the neural Lyapunov function.
  - `V̇`: the Lyapunov decrease function.
  - `training_losses`: a `DataFrame` containing the training losses logged during training,
    with columns:
    - "Iteration": training iteration at which the loss was logged: the iteration
      reported by the optimizer (`state.iter` in the Optimization.jl callback), or the
      number of earlier callbacks for optimizers that do not report one, counted
      continuously across optimization passes when `opt` is a vector.
    - "Loss": the full weighted training loss at that iteration.
    Optimization passes whose optimizer does not support callbacks
    (`!SciMLBase.allowscallback(opt)`) do not invoke the logging callback and contribute no
    progress rows (so `training_losses` is empty when no pass supports callbacks).
"""
function benchmark(
        dynamics::System,
        bounds,
        spec,
        chain,
        strategy,
        opt;
        n,
        fixed_point = nothing,
        optimization_args = [],
        simulation_time,
        ode_solver = AutoTsit5(Rosenbrock23()),
        ode_solver_args = [],
        atol = 1.0e-6,
        endpoint_check = nothing,
        classifier = (V, V̇, x) -> V̇ < zero(V̇),
        init_params = nothing,
        adtype = nothing,
        rng = StableRNG(0),
        sample_alg = LatinHypercubeSample(rng),
        ensemble_alg = EnsembleDistributed(),
        log_frequency = 50
    )
    params = setdiff(parameters(dynamics), unbound_inputs(dynamics))
    f = if isempty(unbound_inputs(dynamics))
        ODEFunction(dynamics)
    else
        ODEInputFunction(dynamics)
    end

    ics = initial_conditions(dynamics)
    p = [Symbolics.value(ics[param]) for param in params]

    bound_vars = map(b -> diff2term(b.variables), bounds)
    _bounds = map(unknowns(dynamics)) do x
        dom = bounds[findfirst(Base.Fix1(===, x), bound_vars)].domain
        (dom.left, dom.right)
    end
    lb = first.(_bounds)
    ub = last.(_bounds)

    default_float_type = if simulation_time isa AbstractFloat
        typeof(simulation_time)
    elseif eltype(p) <: AbstractFloat
        eltype(p)
    elseif eltype(ub) <: AbstractFloat
        eltype(ub)
    elseif eltype(lb) <: AbstractFloat
        eltype(lb)
    else
        Float64
    end

    type_changer = if default_float_type === Float64
        f64
    elseif default_float_type === Float32
        f32
    elseif default_float_type === Float16
        f16
    else
        identity
    end

    init_params = if init_params === nothing
        get_init_params(chain, rng) |> type_changer
    else
        init_params
    end

    fixed_point = if fixed_point === nothing
        zeros(default_float_type, length(bounds))
    else
        fixed_point
    end

    endpoint_check = if endpoint_check === nothing
        (x) -> ≈(x, fixed_point; atol = atol)
    else
        endpoint_check
    end

    @named pde_system = NeuralLyapunovPDESystem(
        dynamics,
        bounds,
        spec;
        fixed_point
    )

    _classifier(V, V̇, x) = classifier(V, V̇, x) || endpoint_check(x)

    return _benchmark(
        pde_system,
        f,
        lb,
        ub,
        spec,
        chain,
        strategy,
        opt;
        n,
        sample_alg,
        classifier = _classifier,
        fixed_point,
        p,
        optimization_args,
        simulation_time,
        ode_solver,
        ode_solver_args,
        endpoint_check,
        init_params,
        adtype,
        ensemble_alg,
        log_frequency
    )
end

function benchmark(
        dynamics,
        lb,
        ub,
        spec,
        chain,
        strategy,
        opt;
        n,
        classifier = (V, V̇, x) -> V̇ < zero(V̇),
        fixed_point = nothing,
        p = SciMLBase.NullParameters(),
        state_syms = [],
        parameter_syms = [],
        optimization_args = [],
        simulation_time,
        ode_solver = AutoTsit5(Rosenbrock23()),
        ode_solver_args = [],
        atol = 1.0e-6,
        endpoint_check = nothing,
        init_params = nothing,
        adtype = nothing,
        rng = StableRNG(0),
        sample_alg = LatinHypercubeSample(rng),
        ensemble_alg = EnsembleDistributed(),
        log_frequency = 50
    )
    default_float_type = if simulation_time isa AbstractFloat
        typeof(simulation_time)
    elseif eltype(p) <: AbstractFloat
        eltype(p)
    elseif eltype(ub) <: AbstractFloat
        eltype(ub)
    elseif eltype(lb) <: AbstractFloat
        eltype(lb)
    else
        Float64
    end

    type_changer = if default_float_type === Float64
        f64
    elseif default_float_type === Float32
        f32
    elseif default_float_type === Float16
        f16
    else
        identity
    end

    init_params = if init_params === nothing
        get_init_params(chain, rng) |> type_changer
    else
        init_params
    end

    fixed_point = if fixed_point === nothing
        zeros(default_float_type, length(lb))
    else
        fixed_point
    end

    endpoint_check = if endpoint_check === nothing
        (x) -> ≈(x, fixed_point; atol = atol)
    else
        endpoint_check
    end

    @named pde_system = NeuralLyapunovPDESystem(
        dynamics,
        lb,
        ub,
        spec;
        fixed_point,
        p,
        state_syms,
        parameter_syms,
    )

    _classifier(V, V̇, x) = classifier(V, V̇, x) || endpoint_check(x)

    return _benchmark(
        pde_system,
        dynamics,
        lb,
        ub,
        spec,
        chain,
        strategy,
        opt;
        n,
        sample_alg,
        classifier = _classifier,
        fixed_point,
        p,
        optimization_args,
        simulation_time,
        ode_solver,
        ode_solver_args,
        endpoint_check,
        init_params,
        adtype,
        ensemble_alg,
        log_frequency
    )
end

function _benchmark(
        pde_system,
        f,
        lb,
        ub,
        spec,
        chain,
        strategy,
        opt;
        n,
        sample_alg,
        classifier,
        fixed_point,
        p,
        optimization_args,
        simulation_time,
        ode_solver,
        ode_solver_args,
        endpoint_check,
        init_params,
        adtype,
        ensemble_alg,
        log_frequency
    )
    # Construct OptimizationProblem
    device = get_device(init_params)
    on_accelerator = _is_accelerator(device)
    if adtype === nothing && on_accelerator
        adtype = DifferentiationInterface.AutoZygote()
    end
    separate_networks = chain isa AbstractVector
    noutputs = get_network_dim(spec.structure)
    if separate_networks
        length(chain) == noutputs || throw(
            DimensionMismatch("The structure needs $noutputs networks, but `chain` has $(length(chain)).")
        )
        any(iszero ∘ LuxCore.parameterlength, chain) && throw(
            ArgumentError(
                "Every network in `chain` needs parameters. Combine a network without \
                parameters with a trained one, e.g., with `Lux.Parallel(vcat, ...)`."
            )
        )
    end
    init_params = _network_init_params(chain, cpud(init_params))
    if strategy isa QuasiRandomTraining && !strategy.resampling && strategy.minibatch > 1
        @warn "NeuralPDE ignores `minibatch` for PDEs, so training uses one fixed set of \
        collocation points. Use `resampling = true` to draw new points at every iteration."
    end
    discretization = PhysicsInformedNN(chain, strategy; init_params)
    opt_prob = discretize(pde_system, discretization; adtype)
    opt_prob.u0 === nothing && throw(ArgumentError("`chain` has no parameters to train."))
    _check_output_dims(opt_prob, separate_networks, noutputs, lb, ub, fixed_point)
    opt_prob = match_parameter_precision(opt_prob, pde_system.ps)
    # Evaluation uses the system parameters of training, whatever the optimizer returns
    p = _with_precision(eltype(opt_prob.u0), p)
    if on_accelerator
        opt_prob = move_to_device(opt_prob, device)
    end

    # Solve OptimizationProblem
    logger = NeuralLyapunovBenchmarkLogger{eltype(opt_prob.u0)}()
    log_loss = LossLoggingCallback(logger, log_frequency)
    training = @timed benchmark_solve(opt_prob, opt, optimization_args, log_loss)
    training_time = training.time

    # Get parameters from optimization result
    phi, θ = get_network_and_parameters(opt_prob, training.value)
    θ = θ |> cpud
    T = eltype(first(θ))
    # Evaluate and simulate the system that was trained on
    V, V̇ = get_numerical_lyapunov_function(
        phi,
        θ,
        spec.structure,
        f,
        fixed_point;
        p
    )

    if neural_controller(spec.structure)
        f = let _f = f, u = get_policy(phi, θ, spec.structure; fixed_point)
            # The solver needs a derivative with the precision of the state; rounding `u`
            # instead could change the dynamics
            ODEFunction((x, _p, t) -> eltype(x).(_f(x, u(x), _p, t)))
        end
    end

    # Sample Lyapunov function and decrease function
    states = sample(n, T.(lb), T.(ub), sample_alg)
    V_samples = vec(V(states))
    V̇_samples = vec(V̇(states))

    (; endpoints, actual, predicted, evaluation_time) = simulate_ensemble(
        eachcol(states),
        V_samples,
        V̇_samples,
        f;
        classifier,
        simulation_time = T(simulation_time),
        p,
        ode_solver,
        ode_solver_args,
        endpoint_check,
        ensemble_alg
    )

    classification = Vector{String}(undef, length(actual))
    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for (i, (a, p)) in enumerate(zip(actual, predicted))
        if a && p
            classification[i] = "TP"
            tp += 1
        elseif !a && p
            classification[i] = "FP"
            fp += 1
        elseif !a && !p
            classification[i] = "TN"
            tn += 1
        else
            classification[i] = "FN"
            fn += 1
        end
    end

    confusion_matrix = DataFrame(
        "Classification" => [
            "True Positives", "False Positives", "True Negatives", "False Negatives",
        ],
        "Count" => [tp, fp, tn, fn]
    )

    state_vars = string.(Symbol.(independent_variables(pde_system)))

    data = DataFrame(
        vcat(
            [
                "Initial " * var => map(x -> x[i], eachcol(states))
                    for (i, var) in enumerate(state_vars)
            ],
            [
                "Final " * var => map(x -> x[i], endpoints)
                    for (i, var) in enumerate(state_vars)
            ],
            [
                "V" => V_samples,
                "dVdt" => V̇_samples,
                "Predicted in RoA" => predicted,
                "Actually in RoA" => actual,
                "Classification" => classification,
            ]
        )
    )

    training_losses = DataFrame("Iteration" => logger.iterations, "Loss" => logger.losses)

    return (;
        confusion_matrix, data, training_time, evaluation_time, θ, phi, V, V̇,
        training_losses,
    )
end

function _pass_optimization_args(prob, opt, optimization_args, log_loss)
    md = pinn_metadata(prob)
    if SciMLBase.allowscallback(opt)
        # Some solvers leave the parameters out of the callback state, or pass only `u`
        redraw!(state) = resample!(something(_state_property(state, :p), prob.p), md)
        return with_training_callback(optimization_args, log_loss, redraw!)
    end
    if resamples(md.disc.strategy)
        @warn "$(nameof(typeof(opt))) does not support callbacks, so it trains on one fixed \
        set of collocation points instead of resampling them at every iteration."
    end
    return optimization_args
end

function benchmark_solve(prob, opt, optimization_args, log_loss)
    start_pass!(log_loss)
    args = _pass_optimization_args(prob, opt, optimization_args, log_loss)
    # A wrapped solution evaluates the networks on a grid exponential in the state dimension
    return solve(prob, opt; wrap = Val(false), args...)
end

function _benchmark_solve_sequence(prob, opt, args_iter, log_loss)
    res = Ref{Any}()
    for (_opt, args) in zip(opt, args_iter)
        _res = benchmark_solve(prob, _opt, args, log_loss)
        prob = remake(prob, u0 = _trained_parameters(_res))
        res[] = _res
    end

    return res[]
end

function benchmark_solve(
        prob, opt::AbstractVector, optimization_args, log_loss
    )
    per_pass = optimization_args isa AbstractVector && !isempty(optimization_args) &&
        !any(arg -> arg isa Pair, optimization_args)
    per_pass || return _benchmark_solve_sequence(
        prob, opt, Iterators.repeated(optimization_args), log_loss
    )
    length(optimization_args) == length(opt) || throw(
        ArgumentError(
            "Got $(length(optimization_args)) sets of `optimization_args` for \
            $(length(opt)) optimizers."
        )
    )
    return _benchmark_solve_sequence(prob, opt, optimization_args, log_loss)
end

function simulate_ensemble(
        states,
        V_samples,
        V̇_samples,
        dynamics;
        classifier,
        simulation_time,
        p,
        ode_solver,
        ode_solver_args,
        ensemble_alg,
        endpoint_check
    )
    predicted = classifier.(V_samples, V̇_samples, states)

    evaluation = @timed begin
        x0 = first(states)
        ensemble_prob = EnsembleProblem(
            ODEProblem(dynamics, x0, simulation_time, p);
            prob_func = (prob, ctx) -> remake(prob, u0 = states[ctx.sim_id]),
            output_func = (sol, ctx) -> (sol.u[end], false),
            u_init = fill(zeros(eltype(x0), size(x0)), length(states)),
            reduction = function (u, data, I)
                u[I] = data
                return u, false
            end
        )

        endpoints = solve(
            ensemble_prob,
            ode_solver,
            ensemble_alg;
            trajectories = length(states),
            ode_solver_args...
        ).u
    end
    evaluation_time = evaluation.time
    endpoints = evaluation.value

    actual = endpoint_check.(endpoints)

    return (; endpoints, actual, predicted, evaluation_time)
end

# Use the discretized network to probe with the same weights and precision as training.
function _check_output_dims(prob, separate_networks, noutputs, lb, ub, fixed_point)
    T = eltype(prob.u0)
    point = map(lb, ub, fixed_point) do a, b, x0
        lo, hi = T(a), T(b)
        isfinite(lo) && isfinite(hi) ? clamp(lo / 2 + hi / 2, lo, hi) : clamp(T(x0), lo, hi)
    end
    x = reshape(collect(point), :, 1)
    networks = pinn_metadata(prob).networks
    # A shared network appears once per output, but its callable returns all outputs.
    state = ProblemState(; u = prob.u0, p = prob.p)
    dims = map(separate_networks ? networks : (first(networks),)) do net
        model = getp(prob, net.NN)(prob)
        weights = getsym(prob, net.θ)(state)
        return size(model(x, weights), 1)
    end
    expected = separate_networks ? fill(1, noutputs) : (noutputs,)
    dims == expected || throw(
        DimensionMismatch(
            "The structure needs $noutputs network outputs, as $(expected) per network, but `chain` \
            gives $(dims)."
        )
    )
    return nothing
end

function get_init_params(chain, rng)
    return if chain isa AbstractArray
        map(chain) do c
            LuxCore.initialparameters(rng, c)
        end
    else
        LuxCore.initialparameters(rng, chain)
    end
end
