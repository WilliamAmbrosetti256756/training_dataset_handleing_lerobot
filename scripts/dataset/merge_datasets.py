"""Merge several LeRobot datasets into one, with safety checks, optionally push it (private by default).

Examples:
    python scripts/dataset/merge_datasets.py BUasY3Phospo/candy_pick BUasY3Phospo/candy_pick_2 \
        --output_repo_id BUasY3Phospo/candy_pick_merged

    python scripts/dataset/merge_datasets.py BUasY3Phospo/quality BUasY3Phospo/candy_pick_merged \
        --output_repo_id BUasY3Phospo/all_real_v2 --push

Before merging it checks that:
  1. all datasets have the same fps, robot_type and features (else: tells you which script fixes it);
  2. no episode appears in two inputs (e.g. merging `quality` with `all_real`, which already contains it).
     Skip this slower check with --skip_duplicate_check, or merge anyway with --allow_duplicates.
Episodes are numbered in the order the datasets are given. Datasets not cached yet are downloaded.
"""
import argparse
import sys

import common  # noqa: F401  (sets HF_HOME before lerobot is imported)
from common import LEROBOT_CACHE, confirm, is_dataset, push, read_info, resolve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="two or more Hub ids or local folders")
    ap.add_argument("--output_repo_id", required=True, help="name of the merged dataset, e.g. BUasY3Phospo/all_real")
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
    out_root = LEROBOT_CACHE / args.output_repo_id

    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from check_duplicates import find_duplicates, load_episodes
    from dataset_info import compare, summary

    # Load (and download if needed) every input.
    rows, datasets = [], []
    for spec in args.datasets:
        repo_id, root = resolve(spec)
        if root == out_root:
            sys.exit(f"error: {repo_id} is also the output; pick another --output_repo_id")
        if not is_dataset(root):
            print(f"{repo_id} not cached - downloading ...")
        datasets.append(LeRobotDataset(repo_id, root=root))
        rows.append((repo_id, root))

    summary(rows)
    if not compare(rows):
        sys.exit("aborted - inputs are not compatible")

    if not args.skip_duplicate_check:
        eps = {}
        for _, root in rows:
            eps.update(load_episodes(root))
        cross = [g for g in find_duplicates(eps, 1e-3) if len({k[0] for k in g[1]}) > 1]
        if cross:
            pairs = sorted({" <-> ".join(sorted({k[0] for k in g[1]})) for g in cross})
            print(f"\n{len(cross)} episode(s) appear in more than one input: {', '.join(pairs)}")
            if not args.allow_duplicates:
                sys.exit("aborted - one input probably already contains another. "
                         "Drop one of them, or pass --allow_duplicates.")
        else:
            print("\nNo shared episodes between the inputs.")

    total_ep = sum(read_info(r)["total_episodes"] for _, r in rows)
    total_fr = sum(read_info(r)["total_frames"] for _, r in rows)
    print(f"\nMerge {len(rows)} datasets -> {args.output_repo_id}  ({total_ep} episodes, {total_fr} frames)")
    print(f"Output folder: {out_root}")
    if out_root.exists():
        print("note: the output folder already exists and will be replaced")
    if not confirm("Merge?", args.yes):
        sys.exit("aborted - nothing changed")
    if out_root.exists():
        import shutil

        shutil.rmtree(out_root)

    merged = merge_datasets(datasets, output_repo_id=args.output_repo_id, output_dir=out_root)
    print(f"Merged: {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames at {out_root}")

    if args.push:
        push(args.output_repo_id, out_root, public=args.public, yes=args.yes)


if __name__ == "__main__":
    main()
