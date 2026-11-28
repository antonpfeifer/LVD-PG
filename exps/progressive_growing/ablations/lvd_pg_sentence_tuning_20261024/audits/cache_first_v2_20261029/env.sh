#!/bin/bash
set -eo pipefail
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/env.sh
export TUNE_ROOT=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/lvd_pg_sentence_tuning_20261024/audits/cache_first_v2_20261029
cd "$TUNE_ROOT"
