#!/bin/bash
#SBATCH --partition=devel
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:25:00
#SBATCH --job-name=si1-wording
set -eu
umask 077
module load ycrc-llm
python3 -u teacher.py examples.jsonl --count "${1:-32}" --workers "${2:-4}"
