"""Build the frozen preprocessed image cache (train/val[/test] + manifest + config).

Every image gets its mask threshold from the per-image rule (D-011) unless ``--mask-rule fixed`` is
given. The output is one folder, ``<frozen-root>/aptos_<size>px_rule``, holding ``train/``, ``val/``,
``manifest.csv`` and ``config.json``. Switch resolution with ``--size``; each size gets its own folder.

Train and validation only by default; ``--allow-test`` is for the final evaluation.

Examples:
    python scripts/cache_preprocessed.py --size 512 --dry-run     # 25 images into *_dryrun
    python scripts/cache_preprocessed.py --size 512 --n-jobs 4
    python scripts/cache_preprocessed.py --size 256 --n-jobs 4    # second, smaller cache
"""
import argparse
from pathlib import Path

import pandas as pd

from fundus.caching import DEFAULT_SPLITS, MASK_RULES, index_raw_images, write_frozen_cache

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=512, help="output side length in pixels (default 512)")
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "configs" / "splits" / "aptos_official_split_v1.csv"))
    parser.add_argument("--source-root", default=str(PROJECT_ROOT / "data" / "processed" / "APTOS-official-split"),
                        help="folder holding the source PNGs")
    parser.add_argument("--pattern", default="*_images/*.png", help="glob under --source-root (flat official-split layout)")
    parser.add_argument("--groups", default=str(PROJECT_ROOT / "data" / "processed" / "aptos_development_duplicate_groups.csv"),
                        help="optional CSV image_id,group_id carried into the manifest if the file exists")
    parser.add_argument("--frozen-root", default=str(PROJECT_ROOT / "data" / "frozen"))
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--mask-rule", choices=MASK_RULES, default="per_image")
    parser.add_argument("--black-threshold", type=int, default=10, help="only for --mask-rule fixed")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-test", action="store_true", help="final evaluation only")
    parser.add_argument("--limit", type=int, default=0, help="process only the first N images (dry run)")
    parser.add_argument("--dry-run", action="store_true", help="shortcut for --limit 25")
    return parser


def load_manifest(path, groups_path=None) -> pd.DataFrame:
    """Read the split CSV and attach ``group_id`` from the duplicate-groups CSV when it exists."""
    manifest = pd.read_csv(path, dtype={"id_code": str, "split": str})
    if groups_path and Path(groups_path).exists():
        groups = pd.read_csv(groups_path, dtype=str).rename(columns={"image_id": "id_code"})
        manifest = manifest.merge(groups[["id_code", "group_id"]], on="id_code", how="left")
    return manifest


def main(argv=None) -> pd.DataFrame:
    """Parse arguments, build the cache, print a summary and return the manifest records."""
    args = build_parser().parse_args(argv)
    limit = 25 if args.dry_run and args.limit <= 0 else args.limit
    manifest = load_manifest(args.manifest, args.groups)
    index = index_raw_images(args.source_root, args.pattern)
    if not index:
        raise SystemExit(f"No images found under {args.source_root} with pattern {args.pattern!r}")

    cache_dir, records = write_frozen_cache(
        manifest, index, args.frozen_root, size=args.size, splits=args.splits, mask_rule=args.mask_rule,
        black_threshold=args.black_threshold, overwrite=args.overwrite, allow_test=args.allow_test, limit=limit,
        progress=True, n_jobs=args.n_jobs, carry_columns=("diagnosis", "group_id"),
        source_root=args.source_root, manifest_name=Path(args.manifest).name)

    disk_mb = sum(p.stat().st_size for p in cache_dir.rglob("*.png")) / 1e6
    print(f"Cached {len(records):,} images to {cache_dir}")
    print(f"Splits: {records['split'].value_counts().to_dict()}")
    print(f"Mask status: {records['mask_status'].value_counts().to_dict()}")
    print(f"Seconds per image: median {records['seconds'].median():.2f}, total {records['seconds'].sum() / 60:.1f} min (CPU)")
    print(f"Disk: {disk_mb:.0f} MB; no retina found: {int((~records['mask_found']).sum())}; upscaled: {int(records['upscaled'].sum())}")
    return records


if __name__ == "__main__":
    main()
