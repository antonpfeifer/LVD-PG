function observed_tokens(raw)
    out=Array{Union{Missing,Int32}}(undef,size(raw))
    for i in eachindex(raw);out[i]=raw[i]<0 ? missing : Int32(raw[i]);end
    out
end
function collapse_position!(compiled,pos,pcs)
    # Each historical low-level PC is univariate. Its complete distribution
    # can therefore be composed exactly with a top categorical leaf.
    m=CuMultiHeadBitsProbCircuit(pcs)
    ids=reshape(Int32.(0:VOCAB-1),:,1)
    lp=Array(loglikelihoods(m,cu(ids),nothing;batch_size=256))
    probabilities=exp.(Float64.(lp));mass=vec(sum(probabilities;dims=1))
    @assert maximum(abs.(mass.-1))<0.005
    probabilities./=reshape(mass,1,:)
    seen=IdDict{ProbCircuit,Bool}();leaves=ProbCircuit[]
    foreach(compiled) do n
        haskey(seen,n) && return
        seen[n]=true
        isinput(n) && randvar(n)==pos && push!(leaves,n)
    end
    weights=hcat([exp.(Float64.(dist(n).logps)) for n in leaves]...)
    @assert size(weights,1)==length(pcs)
    gp=cu(probabilities);gw=cu(weights);gv=gp*gw
    values=Array(gv)
    CUDA.unsafe_free!(gp);CUDA.unsafe_free!(gw);CUDA.unsafe_free!(gv)
    values./=sum(values;dims=1)
    for (i,n) in enumerate(leaves)
        @assert all(>(0),values[:,i])
        n.dist=Categorical(log.(Float32.(values[:,i])))
    end
    maximum(abs.(mass.-1))
end
function compile_token_model(arm,path,data)
    compiled=read_mhpc(path)[1]
    p=Int(data.p);mass_errors=Float64[]
    for pos in 1:p
        work=joinpath(EXP,"models",arm,@sprintf("pos%02d",pos))
        meta=pycall(JSONMOD.loads,PyAny,read(joinpath(work,"manifest.json"),String))
        pcs=ProbCircuit[]
        for row in meta["groups"];append!(pcs,read_mhpc(String(row["checkpoint"])));end
        push!(mass_errors,collapse_position!(compiled,pos,pcs))
        pcs=nothing;GC.gc();CUDA.reclaim()
        println("compiled $arm position $pos/$p");flush(stdout)
    end
    check_compilation(arm,compiled,path,data,mass_errors)
    compiled
end
function check_compilation(arm,compiled,path,data,mass_errors)
    n=min(8,Int(data.n("dev")))
    raw=Int32.(Array(PyArray(pycall(RI.raw_token_block,PyObject,arm,"dev",0,n))))
    observed=observed_tokens(raw)
    tokencheck=validate_heads([compiled],observed)
    root=read_mhpc(path)[1]
    ev=cu(block_evidence(data,"dev",0,n))
    expected=Float64.(vec(Array(loglikelihoods_probcat(CuBitsProbCircuit(root),ev;batch_size=n))))
    actual=Float64.(vec(Array(loglikelihoods(CuMultiHeadBitsProbCircuit([compiled]),cu(observed),nothing;batch_size=n))))
    err=maximum(abs.(actual-expected));@assert err<0.03 "Composed ordinary-token PC disagrees with hierarchical marginal"
    atomic_dump(joinpath(EXP,"results",arm,"compilation_checks.json"),Dict("token_checks"=>tokencheck,
        "hierarchical_vs_compiled_max_nats"=>err,"max_pre_normalization_head_mass_error"=>maximum(mass_errors),
        "full_original_vocabulary"=>VOCAB,"no_embedding_inputs"=>true))
end
