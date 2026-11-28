# Pure cache lookup: never reads embeddings, fits labels, or mutates a cache.
function tuning_cached_token_ids(path::String, ntr::Int, nva::Int, k::Int)
    handle = pyimport("builtins").open(joinpath(dirname(path), "LOCK"), "a")
    pyimport("fcntl").flock(handle, 2)
    try
        isfile(path) || return nothing
        data = try
            NPZ.npzread(path)
        catch
            return nothing
        end
        tr = get(data, "sentence_cls_ids_trn", nothing)
        va = get(data, "sentence_cls_ids_val", Int64[])
        tr === nothing && return nothing
        (ndims(tr) == 1 && ndims(va) == 1) || return nothing
        (length(tr) == ntr && length(va) == nva) || return nothing
        all(x -> x isa Integer && 1 <= x <= k, tr) || return nothing
        all(x -> x isa Integer && 1 <= x <= k, va) || return nothing
        return tr, va
    finally
        pyimport("fcntl").flock(handle, 8)
        handle.close()
    end
end
