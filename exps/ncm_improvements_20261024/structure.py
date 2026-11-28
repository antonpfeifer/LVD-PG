"""HCLT structure initialization and CPU FAISS clustering, copied from the verified baseline."""
import numpy as np
import torch

def chow_liu(codes, valid, states):
    """Maximum-MI Chow-Liu tree; pairwise counts use observed training slots."""
    positions = codes.shape[1]
    scores = np.zeros((positions, positions), dtype=np.float64)
    for i in range(positions):
        for j in range(i):
            keep = valid[:, i] & valid[:, j]
            counts = np.bincount(codes[keep, i].astype(np.int64) * states + codes[keep, j],
                                 minlength=states * states).reshape(states, states).astype(np.float64)
            counts += 0.01 / (states * states)
            joint = counts / counts.sum()
            independent = joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)
            scores[i, j] = scores[j, i] = np.sum(joint * np.log(joint / independent))
    parents = [-1] * positions
    selected = {0}
    while len(selected) < positions:
        candidates = [(scores[parent, child], parent, child) for parent in sorted(selected)
                      for child in range(positions) if child not in selected]
        _, parent, child = max(candidates)
        parents[child] = parent
        selected.add(child)
    return parents


def initial_tree(codes, valid, parents, states, device):
    root = parents.index(-1)
    marginal = np.bincount(codes[valid[:, root], root], minlength=states).astype(np.float64) + 0.1 / states
    initial = torch.as_tensor(marginal / marginal.sum(), dtype=torch.float32, device=device)
    transitions = {}
    for node, parent in enumerate(parents):
        if parent == -1:
            continue
        keep = valid[:, node] & valid[:, parent]
        counts = np.bincount(codes[keep, parent].astype(np.int64) * states + codes[keep, node],
                             minlength=states * states).reshape(states, states).astype(np.float64)
        counts += 0.1 / states
        transitions[node] = torch.as_tensor(counts / counts.sum(1, keepdims=True),
                                            dtype=torch.float32, device=device)
    return initial, transitions


def kmeans(features, clusters, seed=0, centroids=None):
    """Same CPU FAISS K-means family as the existing progressive-growing code."""
    import faiss
    faiss.omp_set_num_threads(4)
    values = np.ascontiguousarray(features, dtype=np.float32)
    dimension = values.shape[1]
    if centroids is None:
        model = faiss.Kmeans(dimension, clusters, niter=25, seed=seed, gpu=False)
        rng = np.random.default_rng(seed)
        sample = values if len(values) <= 100000 else values[rng.choice(len(values), 100000, replace=False)]
        model.train(sample)
        centers = model.centroids
    else:
        # Small two-way splits use explicit initial centroids and Lloyd updates.
        centers = np.ascontiguousarray(centroids, dtype=np.float32)
        for _ in range(25):
            index = faiss.IndexFlatL2(dimension)
            index.add(centers)
            labels = index.search(values, 1)[1][:, 0]
            updated = centers.copy()
            for i in range(clusters):
                if np.any(labels == i):
                    updated[i] = values[labels == i].mean(0)
            if np.allclose(updated, centers):
                break
            centers = updated
    index = faiss.IndexFlatL2(dimension)
    index.add(np.ascontiguousarray(centers))
    labels = index.search(values, 1)[1][:, 0]
    # A degenerate feature cloud must still provide nonempty training heads.
    for i in range(clusters):
        if not np.any(labels == i):
            donor = int(np.argmax(np.bincount(labels, minlength=clusters)))
            row = np.flatnonzero(labels == donor)[-1]
            labels[row] = i
    return labels.astype(np.int64), centers

