"""Inspect LeRobot datasets: size, cameras, tasks, episodes, and whether they can be merged.

Examples:
    python scripts/dataset/dataset_info.py                                  # every dataset in the local cache
    python scripts/dataset/dataset_info.py BUasY3Phospo/kitkat --features   # one dataset, all feature shapes
    python scripts/dataset/dataset_info.py BUasY3Phospo/kitkat --episodes   # per-episode length + task
    python scripts/dataset/dataset_info.py BUasY3Phospo/kitkat BUasY3Phospo/quality --compare

Datasets can be Hub ids or local folders. A Hub id that is not cached yet is fetched
(metadata only, a few KB - no data or videos).
"""
import argparse
import glob
import sys
from pathlib import Path

import common  # noqa: F401  (sets HF_HOME before lerobot is imported)
from common import LEROBOT_CACHE, is_dataset, local_datasets, read_info, resolve


def load_root(spec) -> tuple[str, Path] | None:
    repo_id, root = resolve(spec)
    if not is_dataset(root):
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        try:
            LeRobotDatasetMetadata(repo_id, root=root)  # downloads meta/ only
        except Exception as e:
            print(f"skip {spec}: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
            return None
    return repo_id, root


def size_mb(root: Path) -> float:
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e6


def cameras(info) -> list[str]:
    return [k.removeprefix("observation.images.") for k, v in info["features"].items()
            if v.get("dtype") in ("video", "image")]


def has_data(root: Path) -> bool:
    return bool(glob.glob(str(root / "data" / "**" / "*.parquet"), recursive=True))


def summary(rows):
    head = ["dataset", "episodes", "frames", "fps", "robot_type", "tasks", "cameras", "local MB"]
    table = [head]
    for repo_id, root in rows:
        info = read_info(root)
        local = f"{size_mb(root):.0f}" if has_data(root) else "meta only"
        table.append([repo_id, info["total_episodes"], info["total_frames"], info["fps"], info.get("robot_type"),
                      info.get("total_tasks", "?"), ",".join(cameras(info)), local])
    widths = [max(len(str(r[i])) for r in table) for i in range(len(head))]
    for i, r in enumerate(table):
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
        if i == 0:
            print("  ".join("-" * w for w in widths))


def show_features(repo_id, root):
    info = read_info(root)
    print(f"\n{repo_id}  ({info.get('codebase_version')}, {root})")
    for k, v in info["features"].items():
        print(f"  {k:32s} {v['dtype']:8s} {v.get('shape')}")


def show_episodes(repo_id, root):
    import pandas as pd

    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        print(f"{repo_id}: no episode metadata found")
        return
    eps = pd.concat([pd.read_parquet(f, columns=["episode_index", "tasks", "length"]) for f in files])
    fps = read_info(root)["fps"]
    print(f"\n{repo_id}: {len(eps)} episodes, length min/mean/max = "
          f"{eps.length.min()}/{eps.length.mean():.0f}/{eps.length.max()} frames ({eps.length.mean() / fps:.1f}s avg)")
    for r in eps.sort_values("episode_index").itertuples():
        task = "; ".join(r.tasks) if len(r.tasks) else ""
        print(f"  {r.episode_index:5d}  {r.length:5d} frames  {r.length / fps:6.1f}s  {task}")


def signature(info):
    return {k: (v["dtype"], tuple(v.get("shape") or ())) for k, v in info["features"].items()}


def compare(rows) -> bool:
    """Print merge-compatibility of all datasets against the first one. Returns True if compatible."""
    ref_id, ref_root = rows[0]
    ref = read_info(ref_root)
    ref_sig = signature(ref)
    ok = True
    print(f"\nMerge compatibility (reference: {ref_id})")
    for repo_id, root in rows[1:]:
        info = read_info(root)
        sig = signature(info)
        problems = []
        if info["fps"] != ref["fps"]:
            problems.append(f"fps {info['fps']} != {ref['fps']}")
        if info.get("robot_type") != ref.get("robot_type"):
            problems.append(f"robot_type '{info.get('robot_type')}' != '{ref.get('robot_type')}'  "
                            f"-> set_robot_type.py --repo_ids {repo_id} --robot_type {ref.get('robot_type')}")
        missing = [k for k in ref_sig if k not in sig]
        extra = [k for k in sig if k not in ref_sig]
        if missing or extra:
            problems.append(f"keys differ: missing {missing or '-'}, extra {extra or '-'}  "
                            f"-> rename_camera.py (different names) or remove_feature (extra camera)")
        for k in ref_sig.keys() & sig.keys():
            if ref_sig[k] != sig[k]:
                problems.append(f"{k}: {sig[k]} != {ref_sig[k]}")
        if problems:
            ok = False
            print(f"  ✗ {repo_id}")
            for p in problems:
                print(f"      {p}")
        else:
            print(f"  ✓ {repo_id}")
    print("All datasets can be merged." if ok else "Fix the issues above before merging.")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help="Hub ids or local folders (default: all cached datasets)")
    ap.add_argument("--features", action="store_true", help="list every feature with dtype and shape")
    ap.add_argument("--episodes", action="store_true", help="list every episode with its length and task")
    ap.add_argument("--compare", action="store_true", help="check if the datasets can be merged (fps/robot/features)")
    args = ap.parse_args()

    specs = args.datasets or local_datasets()
    if not specs:
        sys.exit(f"no datasets found in {LEROBOT_CACHE}")
    rows = [r for r in map(load_root, specs) if r]
    if not rows:
        sys.exit("no readable datasets")

    summary(rows)
    if args.features:
        for r in rows:
            show_features(*r)
    if args.episodes:
        for r in rows:
            show_episodes(*r)
    if args.compare:
        if len(rows) < 2:
            sys.exit("--compare needs at least two datasets")
        sys.exit(0 if compare(rows) else 1)


if __name__ == "__main__":
    main()
