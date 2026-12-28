"""
    NeuralLyapunovPDESystem(dynamics::System, bounds, spec; <keyword_arguments>)
    NeuralLyapunovPDESystem(dynamics, lb, ub, spec; <keyword_arguments>)

Construct a `ModelingToolkit.PDESystem` representing the specified neural Lyapunov problem.

# Positional Arguments
  - `dynamics`: the dynamical system being analyzed, represented as a `System` or the
    function `f` such that `ẋ = f(x[, u], p, t)`; either way, the ODE should not depend on
    time and only `t = 0` will be used. (For an example of when `f` would have a `u`
    argument, see [`add_policy_search`](@ref).) If `dynamics isa System`, call
    `mtkcompile(dynamics)` before `NeuralLyapunovPDESystem`, or
    `mtkcompile(dynamics; inputs = ..., split = false)` if the system has unbound inputs.
  - `bounds`: an array of domains, defining the training domain by bounding the states (and
    derivatives, when applicable) of `dynamics`; only used when `dynamics isa
    System`, otherwise use `lb` and `ub`.
  - `lb` and `ub`: the training domain will be ``[lb_1, ub_1]×[lb_2, ub_2]×...``; not used
    when `dynamics isa System`, then use `bounds`.
  - `spec`: a [`NeuralLyapunovSpecification`](@ref) defining the Lyapunov function
    structure, as well as the minimization and decrease conditions.

# Keyword Arguments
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
  - `policy_search::Bool`: whether or not to include a loss term enforcing `fixed_point` to
    actually be a fixed point; defaults to `false`; when `dynamics isa System`, the value
    is inferred by the presence of unbound inputs and when `dynamics` is an `ODEFunction` or
    an `ODEInputFunction`, the value is inferred by the type of `dynamics`.
  - `V_ref`: optional reference Lyapunov function callable as `V_ref(state)`. When provided,
    the `PDESystem` includes the matching equation ``w(x)(V(x) - V_{ref}(x)) = 0``.
  - `policy_ref`: optional reference policy ``\\pi_{ref}`` callable as `policy_ref(state)`.
    When provided, the structure must include a neural controller (see
    [`add_policy_search`](@ref)), and the `PDESystem` includes
    ``w(x)(\\pi(x) - \\pi_{ref}(x)) = 0``.
  - `reference_weight`: optional weight callable as `w(state)`. Used only when `V_ref` or
    `policy_ref` is provided. Defaults to a Gaussian that equals 1 at `fixed_point` and
    decays toward the boundary of the training domain:
    ``w(x) = \\exp\\bigl(-\\sum_i ((x_i - x_{0,i})/s_i)^2\\bigr)``, where
    ``s_i = \\max(x_{0,i} - lb_i, ub_i - x_{0,i})``.
  - `name`: the name of the constructed `PDESystem`.

When `spec.decrease_condition` is a [`SearchExponentialStability`](@ref) (or a
[`RoAAwareDecreaseCondition`](@ref) wrapping one), the constructed `PDESystem` includes a
trainable parameter `k_exp`. Dynamics parameters are substituted with their numeric values
so that NeuralPDE parameter estimation trains only the exponential rate. Discretize with
`param_estim = true` and [`search_exponential_stability_loss`](@ref).
"""
function NeuralLyapunovPDESystem(
        dynamics,
        lb,
        ub,
        spec::NeuralLyapunovSpecification;
        fixed_point = zeros(length(lb)),
        p = SciMLBase.NullParameters(),
        state_syms = [],
        parameter_syms = [],
        V_ref = nothing,
        policy_ref = nothing,
        reference_weight = nothing,
        name
    )::PDESystem
    ########################## Define state symbols ###########################
    state_dim = length(lb)

    # Define state symbols, if not already defined
    if isempty(state_syms)
        state_syms = [Symbol(:x, i) for i in 1:state_dim]
    end
    state = [only(@parameters $s) for s in state_syms]

    ######################## Define parameter symbols #########################
    # Define parameter symbols, if not already defined
    if p == SciMLBase.NullParameters()
        if !isempty(parameter_syms)
            error(
                "Got nonempty parameter_syms when p == SciMLBase.NullParameters(). " *
                    "Please provide p or leave parameter_syms empty."
            )
        end
    elseif isempty(parameter_syms)
        parameter_syms = [Symbol(:p, i) for i in 1:length(p)]
    elseif length(parameter_syms) != length(p)
        error(
            "Length of parameter_syms ($(length(parameter_syms))) and of p ($(length(p)))" *
                " do not match."
        )
    end

    params = [only(@parameters $s) for s in parameter_syms]

    ##################### Define default parameter values #####################
    initial_conditions = if p == SciMLBase.NullParameters()
        Dict()
    else
        Dict([param => param_val for (param, param_val) in zip(params, p)])
    end

    ############################# Define domains ##############################
    domains = [state[i] in (lb[i], ub[i]) for i in 1:state_dim]

    ######################### Check for policy search #########################
    policy_search = neural_controller(spec.structure)

    ########################### Construct PDESystem ###########################
    return _NeuralLyapunovPDESystem(
        dynamics,
        domains,
        spec,
        fixed_point,
        state,
        params,
        initial_conditions,
        policy_search,
        name;
        V_ref,
        policy_ref,
        reference_weight
    )
end

function NeuralLyapunovPDESystem(
        dynamics::Union{ODEFunction, ODEInputFunction},
        lb,
        ub,
        spec::NeuralLyapunovSpecification;
        fixed_point = zeros(length(lb)),
        p = SciMLBase.NullParameters(),
        state_syms = [],
        parameter_syms = [],
        V_ref = nothing,
        policy_ref = nothing,
        reference_weight = nothing,
        name
    )::PDESystem
    if dynamics.mass_matrix !== I
        throw(
            ErrorException(
                "DAEs are not supported at this time. Please supply dynamics" *
                    " without a mass matrix."
            )
        )
    end

    policy_search = neural_controller(spec.structure)
    if policy_search && (dynamics isa ODEFunction)
        throw(
            ErrorException(
                "Got spec.structure isa AbstractNeuralLyapunovStructure{true} when " *
                    "dynamics were supplied as an ODEFunction f(x,p,t)."
            )
        )
    elseif !policy_search && (dynamics isa ODEInputFunction)
        throw(
            ErrorException(
                "Got spec.structure isa AbstractNeuralLyapunovStructure{false} when " *
                    "dynamics were supplied as an ODEInputFunction f(x,u,p,t)."
            )
        )
    end

    # Extract state and parameter symbols from ODEFunction/ODEInputFunction
    s_syms, p_syms = if dynamics.sys isa System
        s_syms = Symbol.(operation.(unknowns(dynamics.sys)))
        p_syms = Symbol.(parameters(dynamics.sys))
        (s_syms, p_syms)
    elseif dynamics.sys isa SymbolCache
        s_syms = variable_symbols(dynamics.sys)
        p_syms = if isnothing(dynamics.sys.parameters)
            []
        else
            keys(dynamics.sys.parameters)
        end
        (s_syms, p_syms)
    else
        ([], [])
    end

    # Override ODEFunction/ODEInputFunction state and parameter symbols when supplied
    if !isempty(state_syms)
        s_syms = state_syms
    end
    if !isempty(parameter_syms)
        p_syms = parameter_syms
    end

    return NeuralLyapunovPDESystem(
        dynamics.f,
        lb,
        ub,
        spec;
        fixed_point,
        p,
        state_syms = s_syms,
        parameter_syms = p_syms,
        V_ref,
        policy_ref,
        reference_weight,
        name
    )
end

function NeuralLyapunovPDESystem(
        dynamics::System,
        bounds,
        spec::NeuralLyapunovSpecification;
        fixed_point = zeros(length(bounds)),
        V_ref = nothing,
        policy_ref = nothing,
        reference_weight = nothing,
        name
    )::PDESystem
    ######################### Check for policy search #########################
    policy_search = !isempty(unbound_inputs(dynamics))
    if policy_search && !neural_controller(spec.structure)
        throw(
            ErrorException(
                "Got unbound inputs in dynamics but spec.structure isa " *
                    "AbstractNeuralLyapunovStructure{false}."
            )
        )
    elseif !policy_search && neural_controller(spec.structure)
        throw(
            ErrorException(
                "Got spec.structure isa AbstractNeuralLyapunovStructure{true} but no " *
                    "unbound inputs in dynamics."
            )
        )
    end

    f = if policy_search
        ODEInputFunction(dynamics)
    else
        ODEFunction(dynamics)
    end

    ########################## Define state symbols ###########################
    # States should all be functions of time, but we just want the symbol
    # e.g., if the state is ω(t), we just want ω
    _state = operation.(unknowns(dynamics))
    state_syms = Symbol.(_state)
    state = [only(@parameters $s) for s in state_syms]

    ###################### Remove derivatives in domains ######################
    domains = map(d -> operation(diff2term(d.variables)) ∈ d.domain, bounds)
    domain_vars = map(d -> d.variables, domains)
    if Set(_state) != Set(domain_vars)
        error(
            "Domain variables from `domains` do not match those extracted from " *
                "`dynamics`. Got $_state from `dynamics` and $domain_vars from `domains`."
        )
    end

    ########################### Construct PDESystem ###########################
    return _NeuralLyapunovPDESystem(
        f.f,
        domains,
        spec,
        fixed_point,
        state,
        setdiff(parameters(dynamics), unbound_inputs(dynamics)),
        initial_conditions(dynamics),
        policy_search,
        name;
        V_ref,
        policy_ref,
        reference_weight
    )
end

function _NeuralLyapunovPDESystem(
        dynamics,
        domains,
        spec::NeuralLyapunovSpecification,
        fixed_point,
        state,
        params,
        initial_conditions,
        policy_search::Bool,
        name;
        V_ref,
        policy_ref,
        reference_weight
    )::PDESystem
    ########################## Unpack specifications ##########################
    structure = spec.structure
    minimization_condition = spec.minimization_condition
    decrease_condition = spec.decrease_condition
    search_condition = _search_exponential_stability(decrease_condition)

    ################## Define Lyapunov function & derivative ##################
    output_dim = get_network_dim(structure)
    control_dim = policy_search ? get_control_dim(structure) : 0
    net_syms = [Symbol(:φ, i) for i in 1:output_dim]
    net = [only(@variables $s(..)) for s in net_syms]

    # φ(x) is the symbolic form of neural network output
    φ(x) = Num.([φi(x...) for φi in net[1:(output_dim - control_dim)]])

    # u(x) is the symbolic form of the control input, when applicable
    if policy_search
        φu(x) = Num.([φi(x...) for φi in net[(output_dim - control_dim + 1):end]])
        _u = get_control_structure(structure)
        u(x) = _u(φu, x, fixed_point)
    end

    # V(x) is the symbolic form of the Lyapunov function
    _V = get_V(structure)
    V(x) = _V(φ, x, fixed_point)

    # When searching for the exponential rate, keep system parameters numeric so
    # NeuralPDE `param_estim = true` trains only `k_exp`.
    dynamics_params = if search_condition === nothing
        params
    else
        _numeric_dynamics_parameters(params, initial_conditions)
    end

    # V̇(x) is the symbolic time derivative of the Lyapunov function
    if policy_search
        f = x -> dynamics(x, u(x), dynamics_params, 0)
    else
        f = x -> dynamics(x, dynamics_params, 0)
    end
    _V̇ = get_V̇(structure)
    Jφ(x) = Symbolics.jacobian(φ(x), x)
    V̇(x) = _V̇(φ, Jφ, x, f(x), fixed_point)


    ################ Define equations and boundary conditions #################
    eqs = Equation[]

    if check_nonnegativity(minimization_condition)
        cond = get_minimization_condition(minimization_condition)::Function
        cond_eq = cond(V, state, fixed_point) .~ 0
        if cond_eq isa Equation
            push!(eqs, cond_eq)
        elseif cond_eq isa AbstractVector{Equation}
            append!(eqs, cond_eq)
        else
            error(
                "Minimization condition function must return an Equation or vector of ",
                "Equations. Instead got $(typeof(cond_eq))."
            )
        end
    end

    if check_decrease(decrease_condition)
        cond = get_decrease_condition(decrease_condition)::Function
        cond_eq = cond(V, V̇, state, fixed_point) .~ 0
        if cond_eq isa Equation
            push!(eqs, cond_eq)
        elseif cond_eq isa AbstractVector{Equation}
            append!(eqs, cond_eq)
        else
            error(
                "Decrease condition function must return an Equation or vector of ",
                "Equations. Instead got $(typeof(cond_eq))."
            )
        end
    end

    if policy_ref !== nothing && !policy_search
        throw(ArgumentError(lazy"policy_ref requires a neural controller from add_policy_search."))
    end
    if V_ref !== nothing || policy_ref !== nothing
        if reference_weight === nothing
            lb, ub = _domain_bounds_for_state(state, domains)
            x0 = collect(fixed_point)
            length(x0) == length(lb) ||
                throw(ArgumentError(lazy"fixed_point must have one value per state."))
            scales = max.(x0 .- lb, ub .- x0)
            all(>(0), scales) ||
                throw(ArgumentError(lazy"The default reference weight requires positive scales."))
            w = exp(-sum(abs2, (state .- x0) ./ scales))
        else
            w = _scalar_reference_value(reference_weight(state))
        end
        if V_ref !== nothing
            push!(eqs, w * (_scalar_reference_value(V(state)) - _scalar_reference_value(V_ref(state))) ~ 0)
        end
        if policy_ref !== nothing
            policy = _vector_reference_value(u(state))
            reference = _vector_reference_value(policy_ref(state))
            length(policy) == length(reference) ||
                throw(ArgumentError(lazy"policy_ref returned $(length(reference)) values for $(length(policy)) controls."))
            append!(eqs, (w .* (policy .- reference)) .~ 0)
        end
    elseif reference_weight !== nothing
        throw(ArgumentError(lazy"reference_weight requires V_ref or policy_ref."))
    end

    bcs = Equation[]

    if check_minimal_fixed_point(minimization_condition)
        V0 = V(fixed_point)
        V0 = V0 isa AbstractVector ? V0[] : V0
        push!(bcs, V0 ~ 0)
    end

    if policy_search
        append!(bcs, f(fixed_point) .~ 0)
    end

    if isempty(eqs) && isempty(bcs)
        error("No training conditions specified.")
    end

    # NeuralPDE requires an equation and a boundary condition, even if they are trivial
    # like φ(0) ~ φ(0), so we remove any trivial equations if they showed up naturally
    # alongside other equations and add some in if we have no other equations
    eqs = filter(eq -> eq != (0 ~ 0), eqs)
    bcs = filter(eq -> eq != (0 ~ 0), bcs)

    if isempty(eqs)
        push!(eqs, φ(fixed_point)[1] ~ φ(fixed_point)[1])
    end
    if isempty(bcs)
        push!(bcs, φ(fixed_point)[1] ~ φ(fixed_point)[1])
    end

    ########################### Construct PDESystem ###########################
    dvs = policy_search ? vcat(φ(state), φu(state)) : φ(state)
    pde_params, pde_initial_conditions = if search_condition === nothing
        (params, initial_conditions)
    else
        _search_rate_pde_parameters(params, search_condition)
    end
    return PDESystem(
        eqs,
        bcs,
        domains,
        state,
        dvs,
        pde_params;
        initial_conditions = pde_initial_conditions,
        name
    )
end

function _domain_bounds_for_state(state, domains)
    length(domains) == length(state) ||
        throw(ArgumentError(lazy"Expected one training-domain bound per state."))
    by_name = Dict(nameof(Symbolics.unwrap(d.variables)) => extrema(d.domain) for d in domains)
    bounds = map(state) do x
        get(by_name, nameof(Symbolics.unwrap(x))) do
            throw(ArgumentError(lazy"No training-domain bound was found for state $x."))
        end
    end
    T = mapreduce(eltype, promote_type, bounds)
    return T[first(b) for b in bounds], T[last(b) for b in bounds]
end

_scalar_reference_value(val) = val
_scalar_reference_value(val::AbstractArray) = only(val)

_vector_reference_value(val) = [val]
_vector_reference_value(val::Tuple) = collect(val)
_vector_reference_value(val::AbstractVector) = collect(val)
_vector_reference_value(val::AbstractArray{T, 0}) where {T} = [val[]]
function _vector_reference_value(val::AbstractArray)
    throw(ArgumentError(lazy"Reference policy values must be scalar or one-dimensional, got size $(size(val))."))
end

_search_exponential_stability(::Any) = nothing
_search_exponential_stability(cond::SearchExponentialStability) = cond
function _search_exponential_stability(cond::RoAAwareDecreaseCondition)
    return _search_exponential_stability(cond.cond)
end

function _numeric_dynamics_parameters(params, initial_conditions)
    (params isa SciMLBase.NullParameters || isempty(params)) && return params
    values = map(params) do param
        haskey(initial_conditions, param) || throw(
            ArgumentError(
                lazy"SearchExponentialStability needs a numeric value for \
                    dynamics parameter $param."
            )
        )
        return Symbolics.value(initial_conditions[param])
    end
    return collect(values)
end

function _search_rate_pde_parameters(params, search_condition::SearchExponentialStability)
    k_exp = only(@parameters k_exp)
    if !(params isa SciMLBase.NullParameters) && !isempty(params)
        param_names = Symbol.(nameof.(Symbolics.unwrap.(params)))
        :k_exp in param_names && throw(
            ArgumentError(
                lazy"Dynamics parameter name `k_exp` collides with the searchable \
                    exponential rate."
            )
        )
    end
    return [k_exp], Dict(k_exp => _inv_softplus(search_condition.k0))
end
