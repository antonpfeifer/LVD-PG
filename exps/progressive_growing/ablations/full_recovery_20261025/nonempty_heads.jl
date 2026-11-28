"""Ensure every requested initial head has a training row in a degenerate k-means split."""
function recovery_nonempty_heads!(labels, heads)
    @assert length(labels) >= heads
    counts = [count(==(head), labels) for head in 1:heads]
    for head in 1:heads
        counts[head] > 0 && continue
        donor = argmax(counts)
        @assert counts[donor] > 1
        index = findfirst(==(donor), labels)
        labels[index] = head
        counts[donor] -= 1
        counts[head] += 1
    end
    @assert all(>(0), counts)
    labels
end
