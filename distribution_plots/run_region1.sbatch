#!/usr/bin/env bash
#SBATCH --job-name=polar-region1
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-polar-region1-%j.out

set -euo pipefail

repo=${POLAREXPRESS_DIR:-/Genomics/pritykinlab/kevin/spatial_polarization/PolarExpress}
xenium=${XENIUM_DIR:-/Genomics/pritykinlab/share/lynch_lab_spatial/tumor_ln_data/10xdata/20251031__184337__20251031/output-XETG00151__0068301__Region_1__20251031__184828}
xenium=${xenium%/}
python_bin=${PYTHON_BIN:-python}

if [[ $# -eq 0 || $1 == --help ]]; then
    cat <<'HELP'
List the exact cluster labels and cell counts:
  bash distribution_plots/run_region1.sbatch --list-labels

Submit one plot per cluster pair and gene (Neat1, Prf1, Gzmb):
  sbatch --mem=32G --time=04:00:00 distribution_plots/run_region1.sbatch 1:10 1:1

Replace the example pairs with values from --list-labels. Activate your Python
environment before submission, or set PYTHON_BIN to its Python executable.
Set CONTACT_DISTANCE_UM and SPLIT_DISTANCE_UM to override the 2 and 3 µm thresholds.
HELP
    exit 0
fi

output_dir=${OUTPUT_DIR:-"$repo/distribution_plots/results/${xenium##*/}/${SLURM_JOB_ID:-local-$$}"}

"$python_bin" - "$xenium" "$output_dir" "$@" <<'PY'
import csv
import sys
from collections import Counter
from pathlib import Path

folder, output = map(Path, sys.argv[1:3])
args = sys.argv[3:]
clustering = folder / "analysis" / "clustering"
sources = [clustering / method / "clusters.csv" for method in
           ("gene_expression_graphclust", "graphclust")]
source = next((path for path in sources if path.is_file()), None)
if source is None:
    sys.exit(f"Could not find the onboard graph-cluster CSV under {clustering}")

with source.open(encoding="utf-8-sig", newline="") as file:
    rows = csv.DictReader(file)
    if not {"Barcode", "Cluster"}.issubset(rows.fieldnames or []):
        sys.exit(f"Expected columns Barcode and Cluster in {source}")
    labels = Counter(row["Cluster"].strip() for row in rows if row["Barcode"].strip())
    labels.pop("", None)
if not labels:
    sys.exit(f"No cluster labels found in {source}")

print(f"Cluster assignments from {source}")
if args == ["--list-labels"]:
    print("label\tcells")
    for label in sorted(labels, key=lambda label: (0, int(label)) if label.isdecimal() else (1, label)):
        print(f"{label}\t{labels[label]}")
    sys.exit(0)

pairs = []
seen = set()
for arg in args:
    pair = tuple(part.strip() for part in arg.split(":"))
    if len(pair) != 2 or any(label not in labels for label in pair):
        sys.exit(f"Invalid cluster pair {arg!r}. Use LABEL_A:LABEL_B with labels from --list-labels.")
    if frozenset(pair) not in seen:
        seen.add(frozenset(pair))
        pairs.append(pair)

output.mkdir(parents=True, exist_ok=True)
with (output / "requests.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["label_a", "label_b", "gene"])
    writer.writerows((a, b, gene) for a, b in pairs for gene in ("Neat1", "Prf1", "Gzmb"))
PY

if [[ $1 == --list-labels ]]; then
    exit 0
fi

echo "Writing plots to $output_dir"
exec "$python_bin" -u "$repo/distribution_plots/plot_distributions.py" \
    "$xenium" "$output_dir/requests.csv" --output-dir "$output_dir" \
    --contact-distance "${CONTACT_DISTANCE_UM:-2}" --split-distance "${SPLIT_DISTANCE_UM:-3}"
