function cpu_logvalue(n, row, memo)
    get!(memo, n) do
        if isinput(n)
            x = row[randvar(n)]
            ismissing(x) ? 0.0 : Float64(dist(n).logps[Int(x)+1])
        elseif ismul(n)
            sum(cpu_logvalue(c, row, memo) for c in inputs(n))
        else
            @assert issum(n)
            values = [Float64(n.params[i]) + cpu_logvalue(c,row,memo) for (i,c) in enumerate(inputs(n))]
            m=maximum(values)
            isfinite(m) ? m+log(sum(exp.(values.-m))) : m
        end
    end
end
function save_tuning_evidence(pcs, mh, gpu, raw, tlens, vlens, batch, cid)
    out=joinpath(ENV["TUNE_WORK"],"evidence")
    mkpath(out)
    tr = Array(loglikelihoods(mh, gpu.trn, nothing; batch_size=batch.trn))
    va = Array(loglikelihoods(mh, gpu.val, nothing; batch_size=batch.val))
    @assert size(tr)==(size(raw.trn,1),length(pcs))
    @assert size(va)==(size(raw.val,1),length(pcs))
    @assert all(isfinite,tr) && all(isfinite,va)
    cpu_error=0.0
    if get(ENV,"TUNE_VERIFY","0")=="1"
        n=min(8,size(tr,1))
        obs=Array(gpu.trn[1:n,:])
        for r in 1:n, h in eachindex(pcs)
            ll=cpu_logvalue(pcs[h],obs[r,:],Dict{Any,Float64}())
            cpu_error=max(cpu_error,abs(ll-tr[r,h]))
            @assert isapprox(ll,tr[r,h];atol=0.005,rtol=1e-5) "CPU/GPU token likelihood disagreement"
        end
        missing_data=fill!(Array{Union{Missing,Int32}}(undef,2,size(raw.trn,2)),missing)
        mass=Array(loglikelihoods(mh,cu(missing_data),nothing;batch_size=2))
        @assert maximum(abs.(mass)) < 0.001 "Unnormalized native token head"
        for pc in pcs
            @assert abs(cpu_logvalue(pc,missing_data[1,:],Dict{Any,Float64}()))<0.001
        end
    end
    pyimport("numpy").savez(joinpath(out,"$(cid).temporary.npz");
        train_ll=tr, validation_ll=va, train_lengths=tlens, validation_lengths=vlens,
        cpu_max_error=cpu_error, cid=cid)
    mv(joinpath(out,"$(cid).temporary.npz"),joinpath(out,"$(cid).npz");force=true)
end
