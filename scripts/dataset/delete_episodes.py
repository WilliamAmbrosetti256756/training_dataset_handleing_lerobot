"""Delete episodes from a LeRobot dataset (e.g. failed or bad recordings), optionally push the result.

Examples:
    # Writes a cleaned copy next to the original: BUasY3Phospo/quality_clean
    python scripts/dataset/delete_episodes.py BUasY3Phospo/quality --episodes 3 17 42

    # Ranges work too; push the result as a private repo
    python scripts/dataset/delete_episodes.py BUasY3Phospo/quality --episodes 10-14 30 --push

    # Overwrite the original (old version kept as quality_old), then update the Hub repo
    python scripts/dataset/delete_episodes.py BUasY3Phospo/quality --episodes 3 --in_place --push

    # Episodes shorter than 3 s (e.g. aborted recordings)
    python scripts/dataset/delete_episodes.py BUasY3Phospo/quality --shorter_than 3

Remaining episodes are re-numbered from 0. Videos are re-encoded, so this takes a few minutes.
Use `dataset_info.py <dataset> --episodes` to see episode indices, lengths and tasks first.
"""
import argparse
import sys

import common  # noqa: F401  (sets HF_HOME before lerobot is imported)
from common import confirm, is_dataset, output_location, prepare_output, push, read_info, resolve


def parse_indices(tokens) -> set[int]:
    out = set()
    for t in tokens:
        for part in t.replace(",", " ").split():
            if "-" in part:
                a, b = part.split("-", 1)
                out.update(range(int(a), int(b) + 1))
            else:
                out.add(int(part))
    return out


def short_episodes(root, seconds: float) -> set[int]:
    import pandas as pd

    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    eps = pd.concat([pd.read_parquet(f, columns=["episode_index", "length"]) for f in files])
    fps = read_info(root)["fps"]
    return set(eps.loc[eps.length < seconds * fps, "episode_index"].astype(int))


def delete(repo_id, root, indices, out_repo, out_root, in_place, yes):
    """Delete `indices` from the dataset and write it to out_root. Returns True on success."""
    from lerobot.datasets.dataset_tools import delete_episodes
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src_root = prepare_output(root, out_root, in_place, yes)
    if src_root is None:
        print(f"skipped {repo_id}")
        return False
    print(f"Deleting {len(indices)} episode(s) from {repo_id} ...")
    new = delete_episodes(LeRobotDataset(repo_id, root=src_root), episode_indices=sorted(indices),
                          output_dir=out_root, repo_id=out_repo)
    print(f"Wrote {out_root}: {new.meta.total_episodes} episodes, {new.meta.total_frames} frames")
    if in_place:
        print(f"Original kept at {src_root} (delete it once you're happy with the result)")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="Hub id or local folder")
    ap.add_argument("--episodes", nargs="+", default=[], metavar="IDX", help="episode indices, e.g. 3 17 20-25")
    ap.add_argument("--shorter_than", type=float, metavar="SEC", help="also delete episodes shorter than SEC seconds")
    ap.add_argument("--new_repo_id", help="name of the result (default: <dataset><suffix>)")
    ap.add_argument("--suffix", default="_clean", help="suffix for the result when no --new_repo_id (default _clean)")
    ap.add_argument("--in_place", action="store_true", help="overwrite the original (backup kept as <name>_old)")
    ap.add_argument("--push", action="store_true", help="push the result to the Hub")
    ap.add_argument("--public", action="store_true", help="new Hub repo is public (default private)")
    ap.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")
    args = ap.parse_args()

    repo_id, root = resolve(args.dataset)
    if not is_dataset(root):
        sys.exit(f"error: {repo_id} is not in the local cache. Run download_dataset.py {repo_id} first.")
    total = read_info(root)["total_episodes"]

    indices = parse_indices(args.episodes)
    if args.shorter_than:
        short = short_episodes(root, args.shorter_than)
        print(f"{len(short)} episode(s) shorter than {args.shorter_than}s: {sorted(short)}")
        indices |= short
    if not indices:
        sys.exit("nothing to delete (pass --episodes and/or --shorter_than)")
    bad = sorted(i for i in indices if not 0 <= i < total)
    if bad:
        sys.exit(f"error: episode(s) {bad} don't exist; {repo_id} has episodes 0-{total - 1}")
    if len(indices) == total:
        sys.exit("error: that would delete every episode")

    out_repo, out_root = output_location(repo_id, root, args.new_repo_id, args.suffix, args.in_place)
    where = f"in place (backup: {root.name}_old)" if args.in_place else f"-> {out_repo}  ({out_root})"
    print(f"{repo_id}: delete {len(indices)} of {total} episodes {sorted(indices)}\n  {where}")
    if not confirm("Apply?", args.yes):
        sys.exit("aborted - nothing changed")

    if delete(repo_id, root, indices, out_repo, out_root, args.in_place, args.yes) and args.push:
        push(out_repo, out_root, public=args.public, yes=args.yes)


if __name__ == "__main__":
    main()
