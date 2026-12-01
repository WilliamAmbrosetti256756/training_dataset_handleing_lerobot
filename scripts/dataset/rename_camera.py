"""Rename camera (or other) feature keys of a LeRobotDataset (v3 format, LeRobot 0.4.x).

Renaming happens on a copy. With --new_repo_id the source is left untouched; without it
(in place) the copy replaces the local source only after it loads correctly.

New version of the same Hub repo (old version kept under the tag 'pre-rename'):
    python scripts/dataset/rename_camera.py \
        --repo_id me/pick_cube \
        --rename '{"observation.images.top": "observation.images.camera1"}' \
        --push --backup_tag pre-rename

Separate, private Hub repo:
    python scripts/dataset/rename_camera.py \
        --repo_id me/pick_cube \
        --new_repo_id me/pick_cube_renamed \
        --rename '{"observation.images.top": "observation.images.camera1"}' \
        --push --private
"""

import argparse
import json
import shutil
from pathlib import Path

import common  # noqa: F401  (sets HF_HOME before huggingface_hub / lerobot are imported)
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME


def rename_column(name: str, mapping: dict[str, str]) -> str:
    for old, new in mapping.items():
        if name == old:
            return new
        for prefix in ("videos/", "stats/"):
            if name.startswith(f"{prefix}{old}/"):
                return f"{prefix}{new}/" + name[len(f"{prefix}{old}/") :]
    return name


def rename_parquet_columns(path: Path, mapping: dict[str, str]) -> None:
    table = pq.read_table(path)
    new_names = [rename_column(c, mapping) for c in table.column_names]
    if new_names != table.column_names:
        pq.write_table(table.rename_columns(new_names), path)


def rename_features(src: Path, dst: Path, mapping: dict[str, str]) -> None:
    info_path = dst / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    features = info["features"]
    for old, new in mapping.items():
        if old not in features:
            raise KeyError(f"'{old}' not in dataset features: {list(features)}")
        if new in features and new not in mapping:
            raise KeyError(f"'{new}' already exists in the dataset")
    # Rebuild dict to keep the original key order.
    info["features"] = {mapping.get(k, k): v for k, v in features.items()}
    info_path.write_text(json.dumps(info, indent=4))

    stats_path = dst / "meta" / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        stats_path.write_text(json.dumps({mapping.get(k, k): v for k, v in stats.items()}, indent=4))

    # Episode metadata (videos/<key>/..., stats/<key>/... columns) and frame data (image features).
    for parquet in [*(dst / "meta" / "episodes").rglob("*.parquet"), *(dst / "data").rglob("*.parquet")]:
        rename_parquet_columns(parquet, mapping)

    for folder in ("videos", "images"):
        for old, new in mapping.items():
            if (dst / folder / old).exists():
                (dst / folder / old).rename(dst / folder / new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo_id", required=True, help="Source dataset (Hub id).")
    parser.add_argument(
        "--new_repo_id",
        default=None,
        help="Name of the renamed dataset. Omit (or pass --repo_id again) to rename in place: "
        "with --push this uploads a new version to the same Hub repo.",
    )
    parser.add_argument("--rename", required=True, help='JSON map, e.g. \'{"old.key": "new.key"}\'.')
    parser.add_argument("--root", default=None, help="Folder of the source dataset (default: HF cache).")
    parser.add_argument("--push", action="store_true", help="Upload the result to the Hub.")
    parser.add_argument("--private", action="store_true", help="Create the Hub repo as private (new repos only).")
    parser.add_argument(
        "--backup_tag",
        default=None,
        help="In-place push only: tag the current Hub version with this name before overwriting it, "
        "so it stays loadable with LeRobotDataset(repo_id, revision=<tag>).",
    )
    args = parser.parse_args()

    mapping = json.loads(args.rename)
    new_repo_id = args.new_repo_id or args.repo_id
    in_place = new_repo_id == args.repo_id

    # Downloads the full dataset (incl. videos) if it is not cached yet.
    src = LeRobotDataset(args.repo_id, root=args.root).root
    if in_place:
        # Work on a copy next to the source; it replaces the source only after everything succeeded.
        work = src.with_name(src.name + ".renaming")
        if work.exists():
            shutil.rmtree(work)
    else:
        work = HF_LEROBOT_HOME / new_repo_id
        if work.exists():
            raise FileExistsError(f"{work} already exists; remove it or pick another --new_repo_id")

    shutil.copytree(src, work, ignore=shutil.ignore_patterns(".cache"))
    rename_features(src, work, mapping)

    ds = LeRobotDataset(new_repo_id, root=work)
    ds[0]  # sanity check: decodes one frame with the new keys
    print("Features:", [k for k in ds.meta.features if k.startswith("observation.")])

    if args.push:
        api = HfApi()
        if in_place and args.backup_tag:
            api.create_tag(args.repo_id, tag=args.backup_tag, repo_type="dataset")
            print(f"Tagged the previous Hub version as '{args.backup_tag}'")

        ds.push_to_hub(private=args.private)

        if in_place:
            # upload_folder never deletes, so remove the video folders under the old names.
            remote_files = api.list_repo_files(args.repo_id, repo_type="dataset")
            for old in mapping:
                if any(f.startswith(f"videos/{old}/") for f in remote_files):
                    api.delete_folder(
                        path_in_repo=f"videos/{old}",
                        repo_id=args.repo_id,
                        repo_type="dataset",
                        commit_message=f"Remove videos/{old} (renamed to {mapping[old]})",
                    )
        print(f"Pushed to https://huggingface.co/datasets/{new_repo_id}")

    if in_place:
        shutil.rmtree(src)
        work.rename(src)
        work = src
    print(f"Renamed dataset at {work}")


if __name__ == "__main__":
    main()
