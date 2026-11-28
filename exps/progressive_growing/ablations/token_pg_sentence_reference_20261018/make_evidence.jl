include(joinpath(ENV["TOKEN_REF_EXP"],"common.jl"))
function main(task)
    arm=String(CFG["arms"][task÷50+1]);pos=task%50+1
    work=joinpath(EXP,"models",arm,@sprintf("pos%02d",pos))
    @assert isfile(joinpath(work,"READY"))
    out=joinpath(EXP,"evidence",arm,@sprintf("pos%02d",pos));mkpath(out)
    isfile(joinpath(out,"READY")) && return
    meta=pycall(JSONMOD.loads,PyAny,read(joinpath(work,"manifest.json"),String))
    pcs=ProbCircuit[];prior=Float64[];headmap=[]
    for row in meta["groups"]
        path=String(row["checkpoint"])
        sha=open(path) do io;bytes2hex(sha256(io));end
        @assert sha==row["sha256"]
        group=read_mhpc(path);@assert length(group)==Int(row["heads"])
        append!(pcs,group)
        append!(prior,fill(Float64(row["n_train"])/length(group),length(group)))
        append!(headmap,[Dict("cid"=>row["cid"],"head"=>h,"sha256"=>sha) for h in 1:length(group)])
    end
    prior./=sum(prior);h=length(pcs);@assert h==Int(meta["heads"])
    m=CuMultiHeadBitsProbCircuit(pcs);check=nothing
    for split in ["train","dev","test"]
        n=Int(RI.split_size(arm,split))
        target=pycall(RI.open_position_output,PyObject,arm,pos,split,h)
        for start in 0:8192:n-1
            stop=min(start+8192,n)
            indices_py,raw_py=RI.token_block(arm,pos,split,start,stop)
            indices=Int64.(Array(indices_py));data=Int32.(Array(raw_py))
            ll=if isempty(indices)
                zeros(Float32,0,h)
            else
                x=cu(data)
                values=Array(loglikelihoods(m,x,nothing;batch_size=256))
                CUDA.unsafe_free!(x);@assert all(isfinite,values)
                if check===nothing && split=="train"
                    check=validate_heads(pcs,data)
                end
                values
            end
            RI.save_position_block(target,start,stop,indices,ll)
        end
        RI.flush(target);target=nothing;GC.gc()
    end
    @assert check!==nothing
    atomic_dump(joinpath(out,"manifest.json"),Dict("arm"=>arm,"position"=>pos,"heads"=>h,
        "head_priors"=>prior,"headmap"=>headmap,"checks"=>check,
        "padding_evidence"=>"log(1)=0 for every head; integer token IDs retained"))
    write(joinpath(out,"READY"),"verified\n")
end
main(parse(Int,ARGS[1]))
