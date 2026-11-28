# Observed-data HCLT progressive-growing student

User requests that the NCM teacher's student PC model observed tokens directly, use HCLT architecture and progressive growing, and permits rebuilding if the existing implementation is unsuitable. The teacher decoder need not itself be tractable; it must be independent and condition on the same LVs as the PC.

Keep the existing trained VQ-VAE fixed. Retain G and Y_i exactly (8 global/128 local code alphabet; only nonempty training global groups are fitted). The student is a mixture of hidden Chow-Liu trees over Y_i, with observed X_i children. Learn its own categorical p_PC(X_i|G,Y_i) from raw token IDs; do not freeze it to the teacher's neural decoder. Share emission parameters across positions/inner heads, matching teacher scope.

Use a tensor backend for conventional HCLT sum/product messages to avoid the existing Julia implementation duplicating each large categorical leaf at every position. Direct token EM, flow-based transition pruning, likelihood-based sample reassignment, flow-selected row duplication with retained sharing, and reclustering using continuous teacher reconstruction features form progressive growing. Preserve exact sums over all latent assignments at scoring.

Use the same8Mtraining/2Mtest sentence arrays/tokenizer. Development selection uses only a fixed internal split of the8Mtraining rows; after freezing structure/budgets, full fits include all8Mrows. Never choose architecture, checkpoints or budgets using the2Mtest. Report aggregate token-normalized perplexity from complete sentence likelihoods, padding marginalized. Preserve earlier experiment/jobs/artifacts.
