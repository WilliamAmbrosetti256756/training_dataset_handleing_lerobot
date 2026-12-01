"""Download LeRobot datasets from the Hub into the local cache (<repo>/.hf/lerobot by default).

Examples:
    python scripts/dataset/download_dataset.py BUasY3Phospo/quality
    python scripts/dataset/download_dataset.py BUasY3Phospo/quality BUasY3Phospo/white_lion
    python scripts/dataset/download_dataset.py BUasY3Phospo/quality --refresh          # re-download (Hub changed)
    python scripts/dataset/download_dataset.py BUasY3Phospo/quality --revision pre-rename   # an older tagged version
    python scripts/dataset/download_dataset.py BUasY3Phospo/quality --no_videos        # data + metadata only

Training downloads datasets automatically; pre-downloading is useful before going offline, before a
GPU-kernel run, or to edit/merge/check a dataset locally.
"""
import argparse
import shutil

import common  # noqa: F401  (sets HF_HOME before lerobot is imported)
from common import confirm, is_dataset, read_info, resolve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo_ids", nargs="+", help="Hub dataset ids, e.g. BUasY3Phospo/quality")
    ap.add_argument("--revision", help="branch, tag or commit to download (default: LeRobot's v3.0 tag)")
    ap.add_argument("--refresh", action="store_true", help="delete the cached copy first and download again")
    ap.add_argument("--no_videos", action="store_true", help="skip videos (much smaller; not enough for training)")
    ap.add_argument("-y", "--yes", action="store_true", help="don't ask before deleting a cached copy")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    for spec in args.repo_ids:
        repo_id, root = resolve(spec)
        if args.refresh and root.exists():
            if not confirm(f"Delete cached {root} and download again?", args.yes):
                continue
            shutil.rmtree(root)
        print(f"{repo_id}: {'updating' if is_dataset(root) else 'downloading'} -> {root}")
        try:
            LeRobotDataset(repo_id, root=root, revision=args.revision, download_videos=not args.no_videos)
        except Exception as e:
            if type(e).__name__ in ("RepositoryNotFoundError", "RevisionNotFoundError", "GatedRepoError"):
                print(f"{repo_id}: not found on the Hub (or no access with your token): "
                      f"{str(e).splitlines()[0]}\n")
                continue
            raise
        info = read_info(root)
        print(f"{repo_id}: {info['total_episodes']} episodes, {info['total_frames']} frames ready\n")


if __name__ == "__main__":
    main()
