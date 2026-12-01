"""Change the robot_type of one or more LeRobotDatasets (v3 format, LeRobot 0.4.x).

`lerobot-edit-dataset --operation.type merge` refuses datasets whose robot_type differs
("Same robot_type is expected ..."). LeRobot has no command to change it, so this script does.
robot_type lives only in meta/info.json (and the copy of it shown on the dataset card), so only
the metadata is downloaded and only those two files are uploaded: no data or videos are touched.

Local cache only (enough for a local merge right after):
    python scripts/dataset/set_robot_type.py --repo_ids BUasY3Phospo/kitkat BUasY3Phospo/candy_pick

Also push to the Hub (old version kept under the tag 'pre-robot-type'):
    python scripts/dataset/set_robot_type.py --repo_ids BUasY3Phospo/kitkat BUasY3Phospo/candy_pick \
        --push --backup_tag pre-robot-type
"""

import argparse
import contextlib
import json

import common  # noqa: F401  (sets HF_HOME before huggingface_hub / lerobot are imported)
from huggingface_hub import CommitOperationAdd, DatasetCard, HfApi
from huggingface_hub.errors import RevisionNotFoundError

from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDatasetMetadata
from lerobot.datasets.utils import create_lerobot_dataset_card


def existing_card_settings(repo_id: str) -> tuple[list[str] | None, str | None]:
    """Keep the tags/license of the current Hub card when it is regenerated."""
    try:
        data = DatasetCard.load(repo_id, repo_type="dataset").data
    except Exception:
        return None, "apache-2.0"
    tags = [t for t in (data.tags or []) if t != "LeRobot"] or None
    return tags, data.license or "apache-2.0"


def set_robot_type(repo_id: str, robot_type: str, root: str | None, push: bool, backup_tag: str | None) -> None:
    # Downloads only meta/ if the dataset is not cached yet.
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    info_path = meta.root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    old = info.get("robot_type")

    if old == robot_type:
        print(f"{repo_id}: robot_type is already '{robot_type}' locally")
    else:
        info["robot_type"] = robot_type
        info_path.write_text(json.dumps(info, indent=4))
        print(f"{repo_id}: robot_type '{old}' -> '{robot_type}' ({info_path})")

    # Sanity check: LeRobot reads the new value back.
    reloaded = LeRobotDatasetMetadata(repo_id, root=meta.root).robot_type
    if reloaded != robot_type:
        raise RuntimeError(f"{repo_id}: expected robot_type '{robot_type}', LeRobot reads '{reloaded}'")

    if not push:
        return

    api = HfApi()
    hub_info = json.loads(
        open(api.hf_hub_download(repo_id, "meta/info.json", repo_type="dataset", revision=CODEBASE_VERSION)).read()
    )
    if hub_info.get("robot_type") == robot_type:
        print(f"{repo_id}: robot_type on the Hub is already '{robot_type}', nothing to push")
        return

    if backup_tag:
        api.create_tag(repo_id, tag=backup_tag, revision=CODEBASE_VERSION, repo_type="dataset")
        print(f"{repo_id}: tagged the previous Hub version as '{backup_tag}'")

    tags, license = existing_card_settings(repo_id)
    card = create_lerobot_dataset_card(tags=tags, dataset_info=info, license=license, repo_id=repo_id)
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=[
            CommitOperationAdd("meta/info.json", info_path.read_bytes()),
            CommitOperationAdd("README.md", str(card).encode()),
        ],
        commit_message=f"Set robot_type to '{robot_type}' (was '{hub_info.get('robot_type')}')",
    )

    # LeRobot loads the 'v3.0' tag by default, so move it to the new commit.
    with contextlib.suppress(RevisionNotFoundError):
        api.delete_tag(repo_id, tag=CODEBASE_VERSION, repo_type="dataset")
    api.create_tag(repo_id, tag=CODEBASE_VERSION, revision=commit.oid, repo_type="dataset")
    print(f"{repo_id}: pushed to https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo_ids", nargs="+", required=True, help="Dataset(s) to change (Hub ids).")
    parser.add_argument("--robot_type", default="so100", help="New robot_type (default: so100).")
    parser.add_argument("--root", default=None, help="Local folder of the dataset (single repo only; default: HF cache).")
    parser.add_argument("--push", action="store_true", help="Also update the dataset(s) on the Hub.")
    parser.add_argument(
        "--backup_tag",
        default=None,
        help="With --push: tag the current Hub version with this name first, so it stays loadable "
        "with LeRobotDataset(repo_id, revision=<tag>). Fails if the tag already exists.",
    )
    args = parser.parse_args()

    if args.root and len(args.repo_ids) > 1:
        parser.error("--root only works with a single --repo_ids entry")

    for repo_id in args.repo_ids:
        set_robot_type(repo_id, args.robot_type, args.root, args.push, args.backup_tag)


if __name__ == "__main__":
    main()
