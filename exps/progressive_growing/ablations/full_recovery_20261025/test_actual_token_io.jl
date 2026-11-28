using PyCall
pushfirst!(PyVector(pyimport("sys")["path"]),ENV["TOKEN_REF_EXP"])
ri=pyimport("refio")
for arm in ["chunk32","sentence","length_control"]
 x=pycall(ri.raw_token_block,PyObject,arm,"dev",0,8)
 y=Int32.(Array(PyArray(x)))
 @assert size(y,1)==8 && all(v->-1<=v<50368,y)
 @assert y==Array(PyArray(x))
end
println("PASS: native Int32 token arrays preserved for all scoring arms")
