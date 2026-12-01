"""Push a local LeRobot dataset to the Hugging Face Hub (private by default).

Examples:
    python scripts/dataset/push_dataset.py BUasY3Phospo/all_real_merged
    python scripts/dataset/push_dataset.py .hf/lerobot/BUasY3Phospo/all_real_merged   # same, as a folder

    # Push under another name, public, with extra tags
    python scripts/dataset/push_dataset.py BUasY3Phospo/all_real_merged \
        --repo_id BUasY3Phospo/all_real_v2 --public --tags so100 smolvla

    # Keep the current Hub version loadable under a tag before overwriting it
    python scripts/dataset/push_dataset.py BUasY3Phospo/quality --backup_tag before-cleanup

The default Hub name is the local folder's <org>/<name>. Pushing to an existing repo only
updates changed files.
"""
import argparse
import sys

import common  # noqa: F401  (sets HF_HOME before lerobot is imported)
from common import is_dataset, push, read_info, resolve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="local folder or the Hub id of a cached dataset")
    ap.add_argument("--repo_id", help="target Hub repo, e.g. BUasY3Phospo/my_dataset (default: same as local)")
    ap.add_argument("--public", action="store_true", help="make a NEW repo public (default private)")
    ap.add_argument("--tags", nargs="*", default=[], help="extra tags for the dataset card")
    ap.add_argument("--no_videos", action="store_true", help="skip uploading videos/")
    ap.add_argument("--large", action="store_true", help="resumable chunked upload (big datasets, flaky network)")
    ap.add_argument("--branch", help="push to a branch instead of main")
    ap.add_argument("--backup_tag", help="tag the current Hub version with this name before pushing")
    ap.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")
    args = ap.parse_args()

    local_id, root = resolve(args.dataset)
    if not is_dataset(root):
        sys.exit(f"error: {root} is not a LeRobot dataset (no meta/info.json)")
    if read_info(root).get("total_episodes", 0) == 0 or not any((root / "data").rglob("*.parquet")):
        sys.exit(f"error: {root.name} has no episodes/data - refusing to push an empty dataset")

    repo_id = args.repo_id or local_id
    if repo_id.count("/") != 1:
        sys.exit(f"error: repo id '{repo_id}' must look like <org>/<name>")

    if args.backup_tag:
        from huggingface_hub import HfApi

        api = HfApi()
        if api.repo_exists(repo_id, repo_type="dataset"):
            api.create_tag(repo_id, tag=args.backup_tag, repo_type="dataset")
            print(f"Tagged the current Hub version as '{args.backup_tag}' "
                  f"(load it with LeRobotDataset('{repo_id}', revision='{args.backup_tag}'))")

    push(repo_id, root, public=args.public, yes=args.yes,
         tags=args.tags or None, push_videos=not args.no_videos, upload_large_folder=args.large, branch=args.branch)


if __name__ == "__main__":
    main()
