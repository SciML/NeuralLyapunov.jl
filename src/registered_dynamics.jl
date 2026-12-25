# Register dynamics as a symbolic array call so NeuralPDE evaluates the original
# Julia function instead of tracing it. NeuralPDE lowers `f(...)[i]` to
# `(getindex).(f(...), i)` and passes each independent variable as a `1 × nbatch`
# slice, so a batched call returns a `1 × nbatch` matrix of per-point outputs.

struct RegisteredDynamics{NIn, NOut, F}
    call::F
end

const _REGISTERED_DYNAMICS_SIGNATURES = Set{Tuple{Int, Int}}()

_batch_values(x::Number) = (x,)
_batch_values(x::AbstractArray) = vec(x)

function _dynamics_output(y, n_out::Integer)
    y isa Number && n_out == 1 && return [y]
    out = collect(y)
    length(out) == n_out || throw(
        ArgumentError(
            "Registered dynamics returned $(length(out)) values, expected $n_out."
        )
    )
    return out
end

function (w::RegisteredDynamics{NIn, NOut, F})(xs::Vararg{Any, NIn}) where {NIn, NOut, F}
    if any(x -> x isa AbstractArray, xs)
        batches = map(_batch_values, xs)
        nbatch = length(first(batches))
        cols = map(1:nbatch) do j
            inp = [batches[i][j] for i in 1:NIn]
            _dynamics_output(w.call(inp), NOut)
        end
        template = xs[findfirst(x -> x isa AbstractArray, xs)]
        return reshape(cols, size(template))
    else
        return _dynamics_output(w.call([xs[i] for i in 1:NIn]), NOut)
    end
end

function _ensure_registered_dynamics!(n_in::Integer, n_out::Integer)
    key = (Int(n_in), Int(n_out))
    key in _REGISTERED_DYNAMICS_SIGNATURES && return nothing
    args = [Symbol(:z, i) for i in 1:n_in]
    decls = [:($a::Real) for a in args]
    @eval begin
        @register_array_symbolic (w::RegisteredDynamics{$n_in, $n_out})($(decls...)) begin
            size = ($n_out,)
            eltype = Real
            ndims = 1
        end
    end
    push!(_REGISTERED_DYNAMICS_SIGNATURES, key)
    return nothing
end

_control_components(u::Number) = (u,)
_control_components(u) = Tuple(u)

function _registered_closed_loop(dynamics, params, policy_search::Bool, nstate::Integer, ncontrol::Integer)
    if policy_search
        return xu -> dynamics(
            xu[1:nstate],
            xu[(nstate + 1):(nstate + ncontrol)],
            params,
            zero(eltype(xu))
        )
    else
        return x -> dynamics(x, params, zero(eltype(x)))
    end
end

function _register_dynamics(dynamics, params, policy_search::Bool, nstate::Integer, ncontrol::Integer)
    n_in = policy_search ? nstate + ncontrol : nstate
    n_out = nstate
    _ensure_registered_dynamics!(n_in, n_out)
    call = _registered_closed_loop(dynamics, params, policy_search, nstate, ncontrol)
    return RegisteredDynamics{n_in, n_out, typeof(call)}(call)
end
