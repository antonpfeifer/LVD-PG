using VariationalJuice, ProbabilisticCircuits, Test, Random
const VJ = VariationalJuice
source = read(ARGS[1], String)
# Exercise the real CPU graph-rewrite section with a deterministic flow mask.
# Only the CUDA flow calculation and its memory cleanup are bypassed.
tail = split(source, "    has_grow_pars = Dict{ProbCircuit,Bool}()"; limit=2)[2]
tail = split(tail, "\nimport ProbabilisticCircuits: init_parameters"; limit=2)[1]
tail = replace(tail, "    PCs.cleanup_memory((mars, mars_mem), (flows, flows_mem), (aggr_flows_gpu, aggr_flows_mem))" => "")
code = """
function regression_rewrite(pcs, node2id, node_grow_flag, split_roots; sigma=0.2, cross_term_discount=0.2)
    has_grow_pars = Dict{ProbCircuit,Bool}()
""" * tail
Base.include_string(VJ, code, "actual_growth_rewrite.jl")

function fixture()
    leaf(v) = PlainInputNode(v, ProbabilisticCircuits.Categorical(log.(Float32[0.5,0.5])))
    shared = leaf(1)
    pcs = ProbCircuit[multiply(shared, leaf(2)), multiply(shared, leaf(2))]
    nodes = ProbCircuit[]
    VJ.foreach(pcs) do n
        push!(nodes, n)
    end
    node2id = Dict(n=>i for (i,n) in enumerate(nodes))
    flags = falses(length(nodes))
    flags[node2id[shared]] = true
    # A positive flow selects root 1. Root 2 has zero flow, but shares a leaf.
    flags[node2id[pcs[1]]] = true
    pcs, node2id, flags
end

@testset "Exact split count for empty and multiple selections" begin
    for selected in [Int[], [1], [2], [1,2]]
        pcs, ids, flags = fixture()
        # Include the case where percentile selection misses all roots.
        fill!(flags, false)
        grown = VJ.regression_rewrite(pcs, ids, flags, selected)
        @test length(grown) == length(pcs)+length(selected)
        for pc in grown
            VJ.foreach([pc]) do n
                if isinput(n)
                    @test isapprox(sum(exp.(dist(n).logps)), 1; atol=1e-6)
                elseif issum(n)
                    @test isapprox(sum(exp.(n.params)), 1; atol=1e-6)
                end
            end
        end
    end
end

Random.seed!(24)
@testset "Only requested roots gain heads despite shared descendants" begin
    pcs, ids, flags = fixture()
    grown = VJ.regression_rewrite(pcs, ids, flags, [1])
    println("requested_new_heads=1 actual_new_heads=", length(grown)-length(pcs))
    @test length(grown) == length(pcs)+1
    @test Set(randvar(n) for n in ProbabilisticCircuits.linearize(grown[3]) if isinput(n)) == Set([1,2])
end
