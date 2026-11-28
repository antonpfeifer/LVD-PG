using PyCall, Printf
const EXP=ENV["TOKEN_REF_EXP"]
pushfirst!(PyVector(pyimport("sys")["path"]),EXP)
const RI=pyimport("refio")
include(joinpath(EXP,"compile_model.jl"))
struct TokensReached <: Exception end
function observed_tokens(raw)
    @assert raw isa Matrix{Int32}
    expected=Int32.(Array(PyArray(pycall(RI.raw_token_block,PyObject,CURRENT_ARM[],"dev",0,8))))
    @assert raw==expected && size(raw,1)==8
    throw(TokensReached())
end
const CURRENT_ARM=Ref("")
for arm in ["chunk32","sentence","length_control"]
    CURRENT_ARM[]=arm
    data=pycall(RI.Evidence,PyObject,arm)
    try
        check_compilation(arm,nothing,"",data,Float64[])
        error("Check did not reach token validation")
    catch error
        error isa TokensReached || rethrow()
        println("PASS actual check_compilation conversion: ",arm)
    end
end
