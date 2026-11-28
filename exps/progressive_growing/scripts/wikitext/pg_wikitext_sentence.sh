#!/usr/bin/env bash
set -e
# Some login/slurm environments enable `set -u` (nounset). Conda's Julia
# activation hook may append to JULIA_DEPOT_PATH before it exists, which then
# aborts activation with: JULIA_DEPOT_PATH: unbound variable.
set +u
export JULIA_DEPOT_PATH="${JULIA_DEPOT_PATH:-}"
export BASE_PATH="/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg"

# Guard against accidental direct submission (sbatch pg_wikitext_sentence.sh):
# without the palma wrapper this lands in the `normal` partition with ~2.5G
# and OOMs during Pkg.instantiate(). Submit via pg_wikitext_sentence_palma.sh.
_req_mem_digits="$(echo "${SLURM_MEM_PER_NODE:-}" | tr -cd '0-9')"
if [ -n "${_req_mem_digits}" ] && [ "${_req_mem_digits}" -gt 0 ] && [ "${_req_mem_digits}" -lt 16000 ]; then
    echo "ERROR: only ${_req_mem_digits}MB allocated (partition: ${SLURM_JOB_PARTITION:-unknown})." >&2
    echo "ERROR: submit via pg_wikitext_sentence_palma.sh (requeue-gpu, 2xA40, 150G) instead." >&2
    exit 1
fi
unset _req_mem_digits
source /scratch/tmp/mpfeife3/bachelorarbeit/miniconda/etc/profile.d/conda.sh
conda activate lvd-pg

export PYTHON=/scratch/tmp/mpfeife3/bachelorarbeit/miniconda/envs/lvd-pg/bin/python
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/julia:${LD_LIBRARY_PATH:-}"

echo "CONDA_PREFIX=$CONDA_PREFIX"
echo "PYTHON=$PYTHON"
which python
which julia

julia -e 'using PyCall; println("PyCall Python: ", PyCall.pyprogramname); pyimport("faiss"); println("faiss ok")'

JULIA_PROJ=$BASE_PATH

julia --project="${JULIA_PROJ}" -e 'using Pkg; println(Pkg.project().path)'
julia --project="${JULIA_PROJ}" -e "using Pkg; Pkg.activate(\"${JULIA_PROJ}\")"
julia --project="${JULIA_PROJ}" -e 'using Pkg; Pkg.instantiate()'

LOG_DIR="${BASE_PATH}/exps/progressive_growing/temp/logs"

run_shard() {
    local start_cid="$1" end_cid="$2" gpuid="$3"
    local log="${LOG_DIR}/pg_wikitext_sentence_02.shard${start_cid}-${end_cid}.dat"
    echo "starting cids ${start_cid}-${end_cid} on GPU ${gpuid}; log: ${log}"
    CUDA_VISIBLE_DEVICES="${gpuid}" julia --project="${JULIA_PROJ}" "${BASE_PATH}/exps/progressive_growing/parallel_PG_sentence.jl" "${start_cid}" "${end_cid}" 400 "wikitext" >"${log}" 2>&1
}

# Range from job args (default: everything). Split into <=100-cid shards,
# one per GPU. A40 nodes have 2 GPUs, so a job covers at most 200 cids;
# run one job per range, e.g. `sbatch ..._palma.sh 1 200` + `... 201 400`.
# Reruns are cheap: finished cids are skipped via their checkpoints.
START_CID="${1:-1}"
END_CID="${2:-400}"
if [ "${END_CID}" -gt $((START_CID + 199)) ]; then
    echo "ERROR: range ${START_CID}-${END_CID} exceeds 200 cids for 2 GPUs; submit one job per <=200-cid range." >&2
    exit 1
fi

# 4 shards x 100 cids, one per GPU, launched in parallel in a single
# allocation (one srun task). `set -e` stays on for setup above; below we
# collect per-shard status explicitly so one failed shard neither aborts
# the others (previously sequential: shard 2-4 waited for shard 1) nor
# trips `set -e` via `wait`.
set +e
pids=()
gpuid=0
cid="${START_CID}"
while [ "${cid}" -le "${END_CID}" ]; do
    shard_end=$((cid + 99))
    if [ "${shard_end}" -gt "${END_CID}" ]; then shard_end="${END_CID}"; fi
    run_shard "${cid}" "${shard_end}" "${gpuid}" &
    pids+=($!)
    gpuid=$((gpuid + 1))
    cid=$((shard_end + 1))
done

SHARD_FAIL=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        echo "shard pid ${pid} failed" >&2
        SHARD_FAIL=1
    fi
done

# `set -e` is kept for the setup phase above, but one failed shard must not
# skip the remaining shards (previously the first CUDA failure aborted the
# whole batch). Report a collective failure at the end instead.
exit "${SHARD_FAIL:-0}"
