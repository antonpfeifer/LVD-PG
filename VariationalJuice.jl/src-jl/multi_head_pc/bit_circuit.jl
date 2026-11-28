using ProbabilisticCircuits: BitsNode, tag_at


# NOTE (packaging): struct moved to src/multi_head_pc/multi_head_bit_circuit.jl (single definition; see src/VariationalJuice.jl).

# Heap-size estimator for the UInt32-addressing guard below.  Mirrors
# BitsProbCircuit construction exactly: each *unique* Categorical input
# node appends 2K+1 Float32s (K log-probs + K+1 parameter-learning scratch),
# and shared subcircuits are converted once (same objectid memoization as
# the foldup_aggregate pass in DirectedAcyclicGraphs).
function estimate_bits_heap_entries(pcs::Vector{<:ProbCircuit})
    seen = Set{UInt}()
    total = Int64(0)
    nleaves = 0
    maxk = 0
    function visit(n::ProbCircuit)
        oid = objectid(n)
        (oid in seen) && return
        push!(seen, oid)
        if isinput(n)
            d = dist(n)
            if d isa PCs.Categorical
                k = PCs.num_categories(d)
                total += Int64(2) * Int64(k) + Int64(1)
                nleaves += 1
                maxk = max(maxk, k)
            end
        else
            for c in inputs(n)
                visit(c)
            end
        end
    end
    for pc in pcs
        visit(pc)
    end
    (total = total, nleaves = nleaves, maxk = maxk)
end

function CuMultiHeadBitsProbCircuit(pcs::Vector{<:ProbCircuit})
    # Guard (2026-10-08): BitsProbCircuit packs every Categorical leaf's
    # parameters into ONE heap vector addressed by UInt32.  Token PCs carry
    # full-vocabulary leaves (K=151643, ~303k entries each), so wide grown
    # structures (e.g. 8 heads x 32 latents on the 108k-row cluster) push the
    # heap past 2^32 entries and die with a cryptic
    # `InexactError: trunc(UInt32, ...)` deep in package code.  Fail fast
    # with the true cause + remediation instead.
    est = estimate_bits_heap_entries(pcs)
    if est.total + Int64(1) > Int64(typemax(UInt32))
        error("Refusing bits conversion: estimated heap is $(est.total) Float32 entries over " *
            "$(est.nleaves) Categorical leaves (max K=$(est.maxk)), exceeding UInt32 addressing " *
            "(2^32-1). BitsProbCircuit would die with `InexactError: trunc(UInt32, ...)` after " *
            "minutes of work. Shrink the structure (fewer heads/latents, stronger pruning) or " *
            "split the conversion per head.")
    end
    # add a fake root node to maximally reuse existing BitsPC code
    fake_pc = summate(pcs...) 

    bpc = BitsProbCircuit(fake_pc)
    BitsNodes = mapreduce(typeof, (x, y) -> Union{x, y}, bpc.nodes)

    # add a tag to all edges that should be skipped
    fake_root_id = length(bpc.nodes)
    down_edges = bpc.edge_layers_down.vectors
    for edge_id = 1 : length(down_edges)
        edge = down_edges[edge_id]
        if edge isa SumEdge && edge.parent_id == fake_root_id
            tag = tag_at(edge.tag, 4)
            new_edge = SumEdge(
                edge.parent_id, edge.prime_id, edge.sub_id,
                edge.logp, tag
            )
            down_edges[edge_id] = new_edge
        end
    end

    root_ids = zeros(UInt32, length(pcs))
    root_pc_set = Set(pcs)
    filled_count = 0
    for node_id = length(bpc.nodes_map) : -1 : 1
        n = bpc.nodes_map[node_id]
        if n in root_pc_set
            root_id = findall(x->x===n, pcs)[1]
            root_ids[root_id] = node_id
            filled_count += 1
        end
        if filled_count >= length(pcs)
            break
        end
    end
    @assert filled_count == length(pcs)
    
    bpc = cu(bpc)
    root_ids = cu(root_ids)

    CuMultiHeadBitsProbCircuit{BitsNodes}(bpc, root_ids)
end

import ProbabilisticCircuits: update_parameters # extend

function update_parameters(mhbpc::CuMultiHeadBitsProbCircuit)
    bpc = mhbpc.bpc
    nodemap = bpc.nodes_map
    
    # copy parameters from sum nodes
    edges = Vector(bpc.edge_layers_up.vectors)
    i = 1
    while i <= length(edges)
        @assert isfirst(edges[i].tag)
        par_id = edges[i].parent_id
        parent = nodemap[par_id]
        if issum(parent)
            ni = num_inputs(parent)
            if par_id !== length(nodemap)
                params(parent) .= map(e -> e.logp, edges[i:i+ni-1])
            end
        else # parent is a product node
            ni = 1
            while !isfirst(edges[i+ni].tag)
                ni += 1
            end
        end
        i += ni
    end
    
    # copy parameters from input nodes
    nodes = Vector(bpc.nodes)
    input_ids = Vector(bpc.input_node_ids)
    heap = Vector(bpc.heap)
    for i in input_ids
        PCs.update_dist(nodemap[i], nodes[i], heap)
    end
    nothing
end