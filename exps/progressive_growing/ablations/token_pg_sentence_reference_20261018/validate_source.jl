const EXP=ENV["TOKEN_REF_EXP"]
function check(x,file)
    if x isa Expr
        @assert !(x.head in [:error,:incomplete]) "$file: $(repr(x))"
        foreach(a->check(a,file),x.args)
    end
end
for file in readdir(EXP;join=true)
    endswith(file,".jl") || continue
    check(Meta.parseall(read(file,String)),file)
    println("Parsed ",basename(file))
end
