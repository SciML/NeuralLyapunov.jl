struct RegisteredDynamics{PolicySearch, F}
    dynamics::F
    nstate::Int
    nparams::Int
end

function RegisteredDynamics{PolicySearch}(dynamics::F, nstate, nparams) where {PolicySearch, F}
    return RegisteredDynamics{PolicySearch, F}(dynamics, nstate, nparams)
end

_control_components(u::Number) = (u,)
_control_components(u) = Tuple(u)

function (w::RegisteredDynamics{PolicySearch})(args::Number...) where {PolicySearch}
    x = collect(args[1:w.nstate])
    control_end = length(args) - w.nparams
    p = w.nparams == 0 ? SciMLBase.NullParameters() : collect(args[(control_end + 1):end])
    t = zero(eltype(x))
    y = if PolicySearch
        u = collect(args[(w.nstate + 1):control_end])
        w.dynamics(x, u, p, t)
    else
        w.dynamics(x, p, t)
    end
    y isa Number && w.nstate == 1 && return [y]
    out = collect(y)
    length(out) == w.nstate || throw(
        ArgumentError(lazy"Registered dynamics returned $(length(out)) values, expected $(w.nstate).")
    )
    return out
end

function (w::RegisteredDynamics)(args...)
    # NeuralPDE broadcasts component indexing over a batch of per-point outputs.
    return broadcast(w, args...)
end

function _symbolic_dynamics(w::RegisteredDynamics, args...)
    operands = Symbolics.unwrap_const.(Symbolics.unwrap.(args))
    first_symbolic = findfirst(arg -> !(arg isa Number), operands)
    isnothing(first_symbolic) && return w(operands...)

    term = Symbolics.term(
        w, operands...; vartype = Symbolics.vartype(operands[first_symbolic]),
        type = Vector{Real}, shape = (1:w.nstate,)
    )
    return collect(Symbolics.wrap(term))
end
