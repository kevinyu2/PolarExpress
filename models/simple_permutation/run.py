"""Find directional enrichment from Xenium masks and transcript assignments."""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "distribution_plots"))

from band_table import cache_identity, read_cache, save_cache
from band_test import test_band_pairs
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
    parser.add_argument("--region-method", choices=("nearest", "bands"), default="nearest")
    parser.add_argument("--band-width-um", type=float, default=3,
                        help="Maximum distance to each boundary segment in band mode, in µm (default: 3)")
    parser.add_argument("--max-labelings", type=int, default=2000,
                        help="Band null enumeration cap per cell in no-simulation mode (default: 2000)")
    parser.add_argument("--band-cache", type=Path, help="Save or reuse a band count table at this .npz path")
    parser.add_argument("--min-qv", type=float, default=20)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--no-simulation", "--nosimulation", action="store_true",
                        help="Use exact null moments and a normal-approximation p-value")
    parser.add_argument("--workers", type=int,
                        help="CPU workers (default: Slurm CPUs per task up to 10, otherwise 1)")
    parser.add_argument("--pair-workers", type=int,
                        help="Concurrent type-pair tests (default: 1 for band simulation, otherwise --workers)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--significance", choices=("raw", "bh"), default="raw",
                        help="Select reported triplets using raw p-values or BH q-values (default: raw)")
    parser.add_argument("--alpha", type=float, help="Reporting cutoff (default: 0.05 for bh, 0.01 for raw)")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args()
    if not math.isfinite(args.boundary_exclusion_um) or args.boundary_exclusion_um < 0:
        parser.error("--boundary-exclusion-um must be nonnegative and finite")
    alpha = args.alpha if args.alpha is not None else (0.01 if args.significance == "raw" else 0.05)
    if not math.isfinite(args.min_qv) or not (0 < alpha <= 1) or args.seed < 0:
        parser.error("use a finite QV, alpha in (0,1] and a nonnegative seed")
    if not args.no_simulation and args.permutations < 2:
        parser.error("use at least two permutations for the simulation path")
    if args.workers is not None and not 1 <= args.workers <= 10:
        parser.error("--workers must be between 1 and 10")
    if args.pair_workers is not None and not 1 <= args.pair_workers <= 10:
        parser.error("--pair-workers must be between 1 and 10")
    bands = args.region_method == "bands"
    if not math.isfinite(args.band_width_um) or args.band_width_um <= 0 or args.max_labelings < 2:
        parser.error("use a positive finite band width and at least two labelings at the cap")
    if args.band_cache is not None and not bands:
        parser.error("--band-cache requires --region-method bands")
    band_width = args.band_width_um if bands else None
    if bands and args.boundary_exclusion_um > band_width:
        parser.error("the boundary exclusion exceeds the band width, so no transcripts can qualify")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    requested = args.workers or (int(allocation) if allocation else 1)
    workers = min(requested, int(allocation), 10) if allocation else requested
    default_pair_workers = 1 if bands and not args.no_simulation else workers
    pair_workers = min(args.pair_workers or default_pair_workers, workers)
    criterion = "raw p" if args.significance == "raw" else "BH q"
    print(f"Reporting triplets with {criterion} <= {alpha:g}", flush=True)
    backend = None
    if args.no_simulation:
        if bands:
            print(f"Null: per-cell enumeration with sampling above {args.max_labelings:,} labelings (CPU)", flush=True)
        else:
            print("Null: exact moments with normal-approximation p-values (CPU)", flush=True)
    else:
        try:
            backend = choose_backend(args.device)
        except RuntimeError as error:
            parser.exit(1, f"{error}\n")
        device_name = "GPU" if backend[0].__name__ == "cupy" else "CPU"
        print(f"Null: {args.permutations:,} simulated region shuffles ({device_name})", flush=True)
        if device_name == "GPU":
            pair_workers = 1
    print(f"Type-pair workers: {pair_workers}; preprocessing workers: {workers}", flush=True)

    labels, source = read_labels(args.xenium_folder, args.labels, args.label_column)
    if bands:
        print(f"Regions: overlapping bands of {band_width:g} µm", flush=True)
    identity = (cache_identity(args.xenium_folder, source, args.label_column, args.band_width_um,
                               args.boundary_exclusion_um, args.min_qv) if args.band_cache else None)
    if args.band_cache and args.band_cache.is_file():
        print(f"Loading band counts from {args.band_cache}", flush=True)
        try:
            table = read_cache(args.band_cache, identity)
        except (OSError, ValueError, KeyError) as error:
            parser.exit(1, f"{error}\n")
    else:
        print(f"Reading cell masks and labels from {source}", flush=True)
        cells, _ = read_masks(args.xenium_folder, None, include_nuclei=False)
        table = count_transcripts(args.xenium_folder, cells, labels, args.boundary_exclusion_um,
                                  args.min_qv, workers=workers, band_width=band_width)
        del cells
        if args.band_cache:
            save_cache(args.band_cache, table, identity)
            print(f"Saved band counts to {args.band_cache}", flush=True)
    unit = "membership atoms" if bands else "regions"
    print(f"Counted {table.counts.sum():,} transcripts in {table.counts.shape[0]:,} {unit}", flush=True)
    if bands:
        stream = test_band_pairs(table, args.permutations, args.seed, no_simulation=args.no_simulation,
                                 cap=args.max_labelings, workers=pair_workers, backend=backend,
                                 retain_cell_counts=False)
    else:
        stream = test_pairs(table, args.permutations, args.seed, args.device,
                            no_simulation=args.no_simulation, workers=pair_workers, backend=backend)
    pairs = []
    for pair in stream:
        print(f"Tested {pair.focal} -> {pair.neighbor} with {len(pair.cells):,} eligible cells", flush=True)
        pairs.append(pair)
    print("Writing triplet and eligible-cell reports", flush=True)
    significant = write_results(args.output_dir, table, pairs, alpha, report_all=bands,
                                significance=args.significance)
    tested = sum(np.count_nonzero(np.isfinite(pair.p)) for pair in pairs)
    print(f"Wrote {significant:,} triplets with {criterion} <= {alpha:g} from {tested:,} tests to {args.output_dir}")


if __name__ == "__main__":
    main()
