include(joinpath(ENV["RANDOM_CLUSTER_EXP"],"train.jl"))

function toy_models()
    cat(p,v) = PlainInputNode(v,Categorical(log.(Float32.(p))))
    shared = cat([0.2,0.3,0.5],1)
    a = summate(multiply(shared,cat([0.7,0.2,0.1],2)),multiply(cat([0.6,0.3,0.1],1),cat([0.1,0.4,0.5],2)))
    b = summate(multiply(shared,cat([0.2,0.5,0.3],2)),multiply(cat([0.1,0.2,0.7],1),cat([0.6,0.3,0.1],2)))
    a.params .= log.(Float32.([0.25,0.75])); b.params .= log.(Float32.([0.6,0.4]))
    ProbCircuit[a,b]
end

pcs = toy_models(); graph = graph_signature(pcs)
ordinary = deepcopy(pcs)
data = hcat(Int32.(mod.(0:80,3)),Int32.(mod.(div.(0:80,3),3)))
# The head posterior is checked against explicit independent probabilities.
prob = zeros(Float64,size(data,1),2)
for i in axes(data,1)
    x,y = data[i,:].+1
    prob[i,1] = .25*[.2,.3,.5][x]*[.7,.2,.1][y] + .75*[.6,.3,.1][x]*[.1,.4,.5][y]
    prob[i,2] = .6*[.2,.3,.5][x]*[.2,.5,.3][y] + .4*[.1,.2,.7][x]*[.6,.3,.1][y]
end
mh = CuMultiHeadBitsProbCircuit(pcs); gpu = cu(data)
ll = Array(loglikelihoods(mh,gpu,nothing;batch_size=size(data,1)))
posterior = exp.(ll .- maximum(ll;dims=2)); posterior ./= sum(posterior;dims=2)
posterior_error = maximum(abs.(posterior .- prob./sum(prob;dims=2)))
@assert posterior_error < 1e-6
marginal_epoch!(mh,gpu;batch_size=size(data,1),pseudocount=0.1,inertia=0.9,shuffle=false)
update_parameters(mh)
root = summate(ordinary...); root.params .= -log(2f0)
bpc = CuBitsProbCircuit(root)
mini_batch_em_with_reg(bpc,gpu,1;batch_size=size(data,1),pseudocount=0.1,
    soft_reg=0.0,soft_reg_width=3,ent_reg=0.0,param_inertia=0.9,shuffle=:once,verbose=false)
update_parameters(bpc)
step_error = maximum(abs.(parameter_vector(pcs).-parameter_vector(ordinary)))
@assert step_error < 2e-5 "Marginal multihead update differs from conventional mixture EM"
@assert graph_signature(pcs) == graph
toy = Dict("posterior_max_error"=>posterior_error,"one_batch_parameter_error"=>step_error,"sharing_preserved"=>true)
atomic_json(joinpath(EXP,"TOY_PASS.json"),toy)
mh = bpc = gpu = pcs = ordinary = root = nothing; GC.gc(); CUDA.reclaim()

# Real 800-category, four-head graph; two complete short epochs and a round-trip.
train_component(61,20261027;smoke=true)
real = JSON.loads(read(joinpath(EXP,"smoke","20261027","61","SMOKE_PASS.json"),String))
atomic_json(joinpath(EXP,"SMOKE_PASS.json"),Dict("toy"=>toy,"real"=>real,
    "manifest_sha256"=>bytes2hex(sha256(read(joinpath(EXP,"PREPARED.json"))))))
println("PASS: exact posteriors, one-step reference EM, complete random reset, graph sharing, real EM, CPU/GPU likelihood, normalization, atomic checkpoint IO")
