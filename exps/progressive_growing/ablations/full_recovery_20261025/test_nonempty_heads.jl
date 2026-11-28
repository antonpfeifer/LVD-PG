using VariationalJuice, ProbabilisticCircuits
include(joinpath(@__DIR__, "nonempty_heads.jl"))
data = Int32[0 0; 0 1; 1 0; 1 1]
labels = ones(Int, size(data,1))
failed = false
try
    joined_hclt([data[labels .== head,:] for head in 1:2], 2; num_cats=2, input_type=Categorical)
catch error
    @assert error isa ArgumentError
    global failed = true
    println("REPRODUCED: empty initial head fails Chow-Liu construction")
end
@assert failed
recovery_nonempty_heads!(labels,2)
pcs = joined_hclt([data[labels .== head,:] for head in 1:2],2; num_cats=2,input_type=Categorical)
@assert length(pcs)==2
@assert labels == recovery_nonempty_heads!(copy(labels),2)
println("PASS: deterministic nonempty training partitions construct both initial heads")
