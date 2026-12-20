#!/usr/bin/env bash
#SBATCH --job-name=polar-permutation
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-polar-permutation-%j.out

set -euo pipefail

repo=${POLAREXPRESS_DIR:-/Genomics/pritykinlab/kevin/spatial_polarization/PolarExpress}
python_bin=${PYTHON_BIN:-${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}}
python_bin=${python_bin:-python}

echo "Python: $python_bin"
exec "$python_bin" -u "$repo/models/simple_permutation/run.py" "$@"
