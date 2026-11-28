# Callbacks intentionally ignore the library's mutable num_hidden_cats keyword.
function build_top(hp,initial,h)
    p=length(hp)
    leaf(pos;num_hidden_cats)=[PlainInputNode(pos,Categorical(log.(vec(initial[pos][k,:])))) for k in 1:h]
    function edge(a,b;num_hidden_cats)
        matrix=fill(Float32(0.5/h),h,h)
        for i in 1:h;matrix[i,i]+=0.5f0;end
        matrix
    end
    root=customized_hclt_p2([(i,i+1) for i in 1:p-1],maximum(hp),h;
        get_leaf_pcs=leaf,get_edge_params=edge,parameterize_leaf_edge=true)
    seen=IdDict{ProbCircuit,Bool}()
    foreach(root) do n
        haskey(seen,n) && return
        seen[n]=true
        if issum(n)
            lp=Float64.(n.params)
            if !all(isfinite,lp)
                n.params .= Float32(-log(length(lp)))
            else
                n.params .= Float32.(lp.-logsum(lp))
            end
        elseif isinput(n)
            @assert length(dist(n).logps)==hp[randvar(n)]
        end
    end
    root
end
function block_evidence(data,split,start,stop)
    Float32.(Array(data.block(split,start,stop)))
end
function full_score(bpc,data,split;save_path=nothing)
    n=Int(data.n(split));batch=Int(CFG["top_batch"])
    values=save_path===nothing ? Float64[] : Vector{Float64}(undef,n)
    total=0.0
    for start in 0:batch:n-1
        stop=min(start+batch,n);ev=cu(block_evidence(data,split,start,stop))
        ll=Float64.(vec(Array(loglikelihoods_probcat(bpc,ev;batch_size=stop-start))))
        @assert all(isfinite,ll)
        total+=sum(ll)
        save_path!==nothing && (values[start+1:stop].=ll)
        CUDA.unsafe_free!(ev)
        if (start÷batch)%64==0;GC.gc(false);end
    end
    save_path!==nothing && NPY.save(save_path,values)
    nt=Int(CFG["budgets"][split])
    Dict("n_sequences"=>n,"n_tokens"=>nt,"sum_loglikelihood"=>total,"bpt"=>-total/log(2.0)/nt)
end
function train_stream_epoch!(bpc,data,seed,epoch)
    n=Int(data.n("train"));batch=Int(CFG["top_batch"])
    order=collect(0:batch:n-1);shuffle!(MersenneTwister(seed+epoch),order)
    for (step,start) in enumerate(order)
        stop=min(start+batch,n);ev=cu(block_evidence(data,"train",start,stop))
        mini_batch_em_with_reg(bpc,ev,1;batch_size=stop-start,
            param_inertia=Float64(CFG["top_inertia"]),param_inertia_end=Float64(CFG["top_inertia"]),
            pseudocount=Float64(CFG["em_pseudocount"]),soft_reg=0.0,soft_reg_width=1,ent_reg=0.0,verbose=false)
        CUDA.unsafe_free!(ev)
        if step%32==0;GC.gc(false);end
        if step%500==0;println("epoch=$epoch batch=$step/$(length(order))");flush(stdout);end
    end
    update_parameters(bpc)
end
