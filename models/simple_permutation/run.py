"""Find directional enrichment from Xenium masks and transcript assignments."""

import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "distribution_plots"))

from counts import count_transcripts
from permutation import choose_backend, test_pairs
from results import write_results
from xenium import read_labels, read_masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xenium_folder", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--labels", type=Path, help="Cell-ID annotation CSV (default: Xenium graph clusters)")
    parser.add_argument("--label-column", default="cell_type")
    parser.add_argument("--boundary-exclusion-um", type=float, default=0)
    parser.add_argument("--min-qv", type=float, default=20)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--no-simulation", "--nosimulation", action="store_true",
                        help="Use exact null moments and a normal-approximation p-value")
    parser.add_argument("--workers", type=int,
                        help="CPU workers (default: Slurm CPUs per task up to 10, otherwise 1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args()
    if not math.isfinite(args.boundary_exclusion_um) or args.boundary_exclusion_um < 0:
        parser.error("--boundary-exclusion-um must be nonnegative and finite")
    if not math.isfinite(args.min_qv) or not (0 < args.alpha <= 1) or args.seed < 0:
        parser.error("use a finite QV, alpha in (0,1] and a nonnegative seed")
    if not args.no_simulation and args.permutations < 2:
        parser.error("use at least two permutations for the simulation path")
    if args.workers is not None and not 1 <= args.workers <= 10:
        parser.error("--workers must be between 1 and 10")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    requested = args.workers or (int(allocation) if allocation else 1)
    workers = min(requested, int(allocation), 10) if allocation else requested
    backend = None
    if args.no_simulation:
        print("Null: exact moments with normal-approximation p-values (CPU)", flush=True)
    else:
        try:
            backend = choose_backend(args.device)
        except RuntimeError as error:
            parser.exit(1, f"{error}\n")
        device_name = "GPU" if backend[0].__name__ == "cupy" else "CPU"
        print(f"Null: {args.permutations:,} simulated region shuffles ({device_name})", flush=True)

    labels, source = read_labels(args.xenium_folder, args.labels, args.label_column)
    print(f"Reading cell masks and labels from {source}", flush=True)
    cells, _ = read_masks(args.xenium_folder, None, include_nuclei=False)
    table = count_transcripts(args.xenium_folder, cells, labels, args.boundary_exclusion_um,
                              args.min_qv, workers=workers)
    del cells
    print(f"Counted {table.counts.sum():,} transcripts in {len(table.regions):,} regions", flush=True)
    pairs = []
    for pair in test_pairs(table, args.permutations, args.seed, args.device,
                           no_simulation=args.no_simulation, workers=workers, backend=backend):
        print(f"Tested {pair.focal} -> {pair.neighbor} with {len(pair.cells):,} eligible cells", flush=True)
        pairs.append(pair)
    significant = write_results(args.output_dir, table, pairs, args.alpha)
    print(f"Wrote {significant:,} significant triplets from {len(pairs) * len(table.genes):,} tests to {args.output_dir}")


if __name__ == "__main__":
    main()
