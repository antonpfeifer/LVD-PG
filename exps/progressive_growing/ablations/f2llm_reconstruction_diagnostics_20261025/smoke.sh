#!/bin/bash
#SBATCH --partition=express
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_reconstruction_diagnostics_20261025/logs/smoke-%j.log
source /scratch/tmp/mpfeife3/bachelorarbeit/lvd-pg/exps/progressive_growing/ablations/f2llm_reconstruction_diagnostics_20261025/env.sh
"$PYTHON" tests.py
"$PYTHON" run.py smoke
