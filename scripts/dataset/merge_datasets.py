"""Merge several LeRobot datasets into one, with safety checks, optionally push it (private by default).

Examples:
    python scripts/dataset/merge_datasets.py BUasY3Phospo/candy_pick BUasY3Phospo/candy_pick_2 \
        --output_repo_id BUasY3Phospo/candy_pick_merged

    # Inputs with different camera names / robot types: harmonize them during the merge
    python scripts/dataset/merge_datasets.py BUasY3Phospo/scripted_twin_accurate_candy \
        BUasY3Phospo/candy_pick_sim BUasY3Phospo/joy_sim --output_repo_id BUasY3Phospo/sim_scripted_joy \
        --rename '{"observation.images.teacher": "observation.images.top", "observation.images.student": "observation.images.wrist"}' \
        --robot_type so100 --push

Steps:
  1. Metadata check (before downloading anything big): all inputs must have the same fps, robot_type
     and features (camera names, shapes, joint names, video settings) - after applying --rename and
     --robot_type. If not, it prints what differs and how to fix it.
  2. Missing inputs are downloaded.
  3. Inputs that need --rename / --robot_type are harmonized in a temporary copy (videos are hard-linked,
     so it's fast and uses no extra space). The original datasets are never changed.
  4. No episode may appear in two inputs (e.g. merging `quality` with `all_real`, which already contains
     it). Skip with --skip_duplicate_check, or merge anyway with --allow_duplicates.
  5. Merge (episodes numbered in the order the datasets are given), then optionally push.
"""
import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path

import common  # noqa: F401  (sets HF_HOME before lerobot is imported)
from common import LEROBOT_CACHE, confirm, is_dataset, push, read_info, resolve

WORK_DIR = LEROBOT_CACHE / ".merge_work"   # temporary harmonized copies, deleted after the merge


def apply_fixes(info: dict, rename: dict, robot_type: str | None) -> tuple[dict, dict]:
    """Return (harmonized info, the subset of `rename` that applies to this dataset)."""
    applicable = {old: new for old, new in rename.items() if old in info["features"]}
    fixed = copy.deepcopy(info)
    fixed["features"] = {applicable.get(k, k): v for k, v in info["features"].items()}
    if robot_type:
        fixed["robot_type"] = robot_type
    return fixed, applicable


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def harmonized_copy(repo_id: str, root: Path, rename: dict, robot_type: str | None) -> Path:
    """Copy a dataset to WORK_DIR with renamed keys / new robot_type. Videos are hard-linked (they are
    only moved to new folder names, never written), everything that gets rewritten is a real copy."""
    from rename_camera import rename_features

    work = WORK_DIR / repo_id
    if work.exists():
        shutil.rmtree(work)
    work.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root / "meta", work / "meta")
    shutil.copytree(root / "data", work / "data")
    for heavy in ("videos", "images"):
        if (root / heavy).exists():
            shutil.copytree(root / heavy, work / heavy, copy_function=_link_or_copy)

    if rename:
        rename_features(root, work, rename)
    if robot_type:
        info_path = work / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        info["robot_type"] = robot_type
        info_path.write_text(json.dumps(info, indent=4))
    return work


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="two or more Hub ids or local folders")
    ap.add_argument("--output_repo_id", required=True, help="name of the merged dataset, e.g. BUasY3Phospo/all_real")
    ap.add_argument("--rename", default="{}",
                    help='JSON map of feature keys to rename in every input that has them, e.g. '
                         '\'{"observation.images.teacher": "observation.images.top"}\'')
    ap.add_argument("--robot_type", help="set this robot_type on every input (e.g. so100)")
    ap.add_argument("--skip_duplicate_check", action="store_true", help="don't check for shared episodes")
    ap.add_argument("--allow_duplicates", action="store_true", help="merge even if inputs share episodes")
    ap.add_argument("--push", action="store_true", help="push the merged dataset to the Hub")
    ap.add_argument("--public", action="store_true", help="new Hub repo is public (default private)")
    ap.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")
    args = ap.parse_args()

    if len(args.datasets) < 2:
        sys.exit("error: give at least two datasets to merge")
    if args.output_repo_id.count("/") != 1:
        sys.exit("error: --output_repo_id must look like <org>/<name>")
    try:
        rename = json.loads(args.rename)
        assert isinstance(rename, dict)
    except (json.JSONDecodeError, AssertionError):
        sys.exit("error: --rename must be a JSON object; wrap it in single quotes")
    out_root = LEROBOT_CACHE / args.output_repo_id

    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    from check_duplicates import find_duplicates, load_episodes
    from dataset_info import compare_infos, summary

    # 1. Metadata only (a few KB per dataset) -> compatibility check before any big download.
    inputs = []  # (repo_id, root, rename subset)
    fixed_infos = []
    for spec in args.datasets:
        repo_id, root = resolve(spec)
        if root == out_root:
            sys.exit(f"error: {repo_id} is also the output; pick another --output_repo_id")
        if not is_dataset(root):
            LeRobotDatasetMetadata(repo_id, root=root)
        fixed, applicable = apply_fixes(read_info(root), rename, args.robot_type)
        inputs.append((repo_id, root, applicable))
        fixed_infos.append((repo_id, fixed))

    summary([(r, root) for r, root, _ in inputs])
    unused = set(rename) - {k for _, _, a in inputs for k in a}
    if unused:
        print(f"\nnote: --rename keys not found in any input: {sorted(unused)}")
    for repo_id, root, applicable in inputs:
        changes = [f"{o.removeprefix('observation.images.')} -> {n.removeprefix('observation.images.')}"
                   for o, n in applicable.items()]
        old_robot = read_info(root).get("robot_type")
        if args.robot_type and old_robot != args.robot_type:
            changes.append(f"robot_type {old_robot} -> {args.robot_type}")
        if changes:
            print(f"harmonize {repo_id}: {', '.join(changes)}")
    if not compare_infos(fixed_infos, merge_hints=True):
        sys.exit("aborted - inputs are not compatible (nothing was downloaded or changed)")

    # 2. Full download of missing data/videos.
    for repo_id, root, _ in inputs:
        if not any((root / "data").rglob("*.parquet")):
            print(f"{repo_id} not fully cached - downloading ...")
        LeRobotDataset(repo_id, root=root)

    try:
        # 3. Harmonized temporary copies where needed.
        roots = []
        for repo_id, root, applicable in inputs:
            needs_robot = args.robot_type and read_info(root).get("robot_type") != args.robot_type
            if applicable or needs_robot:
                roots.append((repo_id, harmonized_copy(repo_id, root, applicable,
                                                       args.robot_type if needs_robot else None)))
            else:
                roots.append((repo_id, root))

        # 4. Shared episodes between inputs.
        if not args.skip_duplicate_check:
            eps = {}
            for repo_id, root in roots:
                eps.update({(repo_id, i): t for (_, i), t in load_episodes(root).items()})
            cross = [g for g in find_duplicates(eps, 1e-3) if len({k[0] for k in g[1]}) > 1]
            if cross:
                pairs = sorted({" <-> ".join(sorted({k[0] for k in g[1]})) for g in cross})
                print(f"\n{len(cross)} episode(s) appear in more than one input: {', '.join(pairs)}")
                if not args.allow_duplicates:
                    sys.exit("aborted - one input probably already contains another. "
                             "Drop one of them, or pass --allow_duplicates.")
            else:
                print("\nNo shared episodes between the inputs.")

        # 5. Merge.
        total_ep = sum(read_info(r)["total_episodes"] for _, r in roots)
        total_fr = sum(read_info(r)["total_frames"] for _, r in roots)
        print(f"\nMerge {len(roots)} datasets -> {args.output_repo_id}  ({total_ep} episodes, {total_fr} frames)")
        print(f"Output folder: {out_root}")
        if out_root.exists():
            print("note: the output folder already exists and will be replaced")
        if not confirm("Merge?", args.yes):
            sys.exit("aborted - nothing changed")
        if out_root.exists():
            shutil.rmtree(out_root)

        datasets = [LeRobotDataset(repo_id, root=root) for repo_id, root in roots]
        merged = merge_datasets(datasets, output_repo_id=args.output_repo_id, output_dir=out_root)
        print(f"Merged: {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames at {out_root}")
    finally:
        if WORK_DIR.exists():
            shutil.rmtree(WORK_DIR)

    if args.push:
        push(args.output_repo_id, out_root, public=args.public, yes=args.yes)


if __name__ == "__main__":
    main()
