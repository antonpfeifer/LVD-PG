using ProbabilisticCircuits, VariationalJuice
function checkpoint_path(folder,name)
    compressed=joinpath(folder,name*".jpc.gz")
    plain=joinpath(folder,name*".jpc")
    isfile(compressed) ? compressed : (isfile(plain) ? plain : compressed)
end
function atomic_pc(path,pcs)
    if endswith(path,".gz")
        temporary=path*".pending.jpc.gz"
        buffer=IOBuffer()
        write(buffer,summate(pcs...),ProbabilisticCircuits.JpcFormat())
        payload=take!(buffer)
        open(temporary,"w") do io
            zipped=ProbabilisticCircuits.GzipCompressorStream(io;level=1)
            try
                write(zipped,payload)
            finally
                close(zipped)
            end
        end
    else
        temporary=path*".pending.jpc"
        write_mhpc(temporary,pcs)
    end
    mv(temporary,path;force=true)
end

mktempdir() do dir
 pc=PlainInputNode(1,Categorical(log.(Float32[0.2,0.8])))
 raw=joinpath(dir,"plain.jpc");compressed=joinpath(dir,"compressed.jpc.gz")
 write_mhpc(raw,[pc]);atomic_pc(compressed,[pc])
 contents=open(compressed,"r") do io
  zipped=ProbabilisticCircuits.GzipDecompressorStream(io)
  try read(zipped,String) finally close(zipped) end
 end
 @assert contents==read(raw,String)
 @assert isapprox(dist(read_mhpc(compressed)[1]).logps,dist(pc).logps;atol=1e-6)
 println("PASS: buffered gzip preserves exact JPC bytes and reader probabilities")
end
