"""Command-line interface for running bluedwarf OOCO surveys, limits, and cache inspection."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from bluedwarf.analysis import (
    LOCAL_M_DWARF_DENSITY_PC3,
    LOCAL_WD_DENSITY_PC3,
    compute_space_density_upper_limit,
)
from bluedwarf.catalogs import DEFAULT_CACHE_DIR, GaiaCatalog, TmassCatalog, WiseCatalog
from bluedwarf.pipelines import (
    run_black_dwarf_census,
    run_blue_dwarf_census,
    run_catwise_dropout_survey,
    run_dyson_swarm_census,
    run_extragalactic_k3_survey,
)
from bluedwarf.targets import DEFAULT_TARGETS


def _export_dataframe(df: pl.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix == ".csv":
        df.write_csv(out_path)
    else:
        df.write_parquet(out_path)
    print(f"Exported {len(df)} rows to {out_path}")


def _cmd_targets(_args: argparse.Namespace) -> int:
    for slug, target in DEFAULT_TARGETS.items():
        print(f"[{slug}] {target.name}")
        print(f"  Summary : {target.summary}")
        print(f"  Surveys : {', '.join(target.primary_surveys)}")
    return 0


def _cmd_limits(args: argparse.Namespace) -> int:
    ref_density: float | None = None
    ref_label: str | None = None
    if args.target == "blue-dwarf":
        ref_density = LOCAL_M_DWARF_DENSITY_PC3
        ref_label = "local M-dwarf density"
    elif args.target == "black-dwarf":
        ref_density = LOCAL_WD_DENSITY_PC3
        ref_label = "local white-dwarf density"

    res = compute_space_density_upper_limit(
        args.target,
        n_detections=args.detections,
        distance_max_pc=args.max_dist_pc,
        confidence_level=args.confidence,
        completeness=args.completeness,
        scale_height_pc=args.scale_height_pc,
        reference_density_pc3=ref_density,
        reference_label=ref_label,
    )
    print(f"Target class            : {res.target_class}")
    print(f"Detections (k)          : {res.n_detections} (CL={res.confidence_level:.0%})")
    print(f"Poisson upper count     : {res.poisson_upper_count:.3f}")
    print(f"Distance limit          : {res.distance_max_pc:.1f} pc")
    print(f"Effective volume        : {res.effective_volume_pc3:,.0f} pc^3")
    print(
        f"Space-density limit     : < {res.density_upper_limit_pc3:.3e} pc^-3 "
        f"(< {res.density_upper_limit_per_1e6_pc3:.2f} per 10^6 pc^3)"
    )
    if res.fraction_of_reference is not None:
        print(
            f"Fraction of reference   : < {res.fraction_of_reference:.3e} "
            f"({res.reference_label})"
        )
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir)
    if not cache_dir.exists():
        print(f"Cache directory does not exist: {cache_dir}")
        return 0
    files = sorted(cache_dir.glob("*.parquet"))
    if not files:
        print(f"No Parquet cache files in {cache_dir}")
        return 0

    total_bytes = 0
    print(f"Cached Parquet files in {cache_dir}:")
    for path in files:
        size = path.stat().st_size
        total_bytes += size
        nrows = pl.scan_parquet(path).select(pl.len()).collect().item()
        print(f"  {path.name:52s}  {nrows:6d} rows  {size / 1024:8.1f} KiB")
    print(f"Total: {len(files)} files, {total_bytes / (1024 * 1024):.2f} MiB")
    return 0


def _shells_for_max_dist(
    max_dist_pc: float, base: Sequence[float]
) -> list[tuple[float, float | None]]:
    edges = sorted(d for d in base if d < max_dist_pc) + [max_dist_pc]
    shells: list[tuple[float, float | None]] = []
    prev_d: float | None = None
    for d in edges:
        plx_min = 1000.0 / d
        plx_max = None if prev_d is None else 1000.0 / prev_d
        shells.append((plx_min, plx_max))
        prev_d = d
    return shells


def _cmd_run(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir)
    gaia = GaiaCatalog(release="gaiadr3", cache_dir=cache_dir)
    wise = WiseCatalog(cache_dir=cache_dir)
    tmass = TmassCatalog(cache_dir=cache_dir)

    track = args.track
    if track == "blue-dwarf":
        shells = _shells_for_max_dist(args.max_dist_pc, (100.0, 200.0, 300.0))
        res = run_blue_dwarf_census(
            gaia,
            parallax_shells_mas=shells,
            limit_per_shell=args.limit,
            include_2mass=not args.no_2mass,
            fetch_gaia_ap=not args.no_ap,
        )
        print(
            f"Blue Dwarf Census (<= {args.max_dist_pc:.0f} pc): "
            f"raw={res.raw_count}, filtered={len(res.candidates)}, clean={res.clean_count}"
        )
        print(
            f"95% CL upper limit: < {res.upper_limit.density_upper_limit_pc3:.3e} pc^-3"
        )
        df = res.candidates
    elif track == "black-dwarf":
        shells = _shells_for_max_dist(args.max_dist_pc, (50.0, 100.0))
        res = run_black_dwarf_census(
            gaia,
            parallax_shells_mas=shells,
            limit_per_shell=args.limit,
            include_ir=not args.no_2mass,
        )
        print(
            f"Black Dwarf Census (<= {args.max_dist_pc:.0f} pc): "
            f"raw={res.raw_count}, filtered={len(res.candidates)}, clean={res.clean_count}"
        )
        print(
            f"95% CL upper limit: < {res.upper_limit.density_upper_limit_pc3:.3e} pc^-3"
        )
        df = res.candidates
    elif track == "catwise-dropout":
        df = run_catwise_dropout_survey(wise, gaia, limit_per_field=args.limit)
        n_drop = int((~df["has_gaia_counterpart"]).sum()) if not df.is_empty() else 0
        print(f"CatWISE Optical-Dropout Survey: total={len(df)}, dropouts={n_drop}")
    elif track == "dyson-swarm":
        shells = _shells_for_max_dist(args.max_dist_pc, (50.0, 100.0, 150.0))
        res = run_dyson_swarm_census(
            gaia,
            parallax_shells_mas=shells,
            limit_per_shell=args.limit,
            include_2mass=not args.no_2mass,
            fetch_gaia_ap=not args.no_ap,
        )
        print(
            f"Dyson Swarm Census (<= {args.max_dist_pc:.0f} pc): "
            f"raw={res.raw_count}, filtered={len(res.candidates)}, clean={res.clean_count}"
        )
        df = res.candidates
    elif track == "kardashev-iii":
        df = run_extragalactic_k3_survey(tmass, wise, limit_per_field=args.limit)
        print(f"Extragalactic Kardashev Type III Survey: matched galaxies={len(df)}")
    else:
        raise ValueError(f"Unknown track: {track}")

    if args.out and not df.is_empty():
        _export_dataframe(df, Path(args.out))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bluedwarf",
        description="Search public astrophysics archives for Out-of-Context Objects (OOCOs).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_targets = sub.add_parser("targets", help="List supported OOCO target classes.")
    p_targets.set_defaults(func=_cmd_targets)

    p_limits = sub.add_parser("limits", help="Compute Poisson space-density upper limits.")
    p_limits.add_argument(
        "--target",
        choices=("blue-dwarf", "black-dwarf", "dyson-swarm"),
        default="blue-dwarf",
    )
    p_limits.add_argument("--detections", type=int, default=0)
    p_limits.add_argument("--max-dist-pc", type=float, default=300.0)
    p_limits.add_argument("--confidence", type=float, default=0.95)
    p_limits.add_argument("--completeness", type=float, default=0.85)
    p_limits.add_argument("--scale-height-pc", type=float, default=300.0)
    p_limits.set_defaults(func=_cmd_limits)

    p_cache = sub.add_parser("cache", help="Inspect cached Parquet TAP query results.")
    p_cache.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p_cache.set_defaults(func=_cmd_cache)

    p_run = sub.add_parser("run", help="Run a live/cached OOCO candidate survey track.")
    p_run.add_argument(
        "track",
        choices=("blue-dwarf", "black-dwarf", "catwise-dropout", "dyson-swarm", "kardashev-iii"),
    )
    p_run.add_argument("--max-dist-pc", type=float, default=100.0)
    p_run.add_argument("--limit", type=int, default=200)
    p_run.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p_run.add_argument("--no-2mass", action="store_true")
    p_run.add_argument("--no-ap", action="store_true")
    p_run.add_argument("--out", default=None, help="Optional Parquet or CSV output path.")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
