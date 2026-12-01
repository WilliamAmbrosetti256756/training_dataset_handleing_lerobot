"""Shared helpers for the dataset scripts.

Import this module BEFORE anything from `lerobot`: it points HF_HOME at <repo>/.hf (unless
HF_HOME is already set), and LeRobot reads that location once, at import time.

Datasets can be given to every script either as a Hub id (`BUasY3Phospo/kitkat`) or as a local
folder (`.hf/lerobot/BUasY3Phospo/kitkat`).
"""
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".hf"))
LEROBOT_CACHE = Path(os.environ.get("HF_LEROBOT_HOME", Path(os.environ["HF_HOME"]) / "lerobot"))


def resolve(spec: str | Path) -> tuple[str, Path]:
    """Map a Hub id or local folder to (repo_id, local_root). The folder may not exist yet."""
    p = Path(spec).expanduser()
    if p.is_dir():
        p = p.resolve()
        return f"{p.parent.name}/{p.name}", p
    spec = str(spec)
    if spec.count("/") != 1:
        sys.exit(f"error: '{spec}' is neither an existing folder nor a Hub id like <org>/<name>")
    return spec, LEROBOT_CACHE / spec


def is_dataset(root: Path) -> bool:
    return (root / "meta" / "info.json").is_file()


def read_info(root: Path) -> dict:
    return json.loads((root / "meta" / "info.json").read_text())


def local_datasets() -> list[Path]:
    """All datasets in the local cache (folders with meta/info.json)."""
    return sorted(p.parent.parent for p in LEROBOT_CACHE.glob("*/*/meta/info.json"))


def confirm(msg: str, yes: bool = False) -> bool:
    if yes:
        return True
    try:
        return input(f"{msg} [y/N] ").strip().lower() == "y"
    except EOFError:
        return False


def hub_user() -> str:
    from huggingface_hub import HfApi

    try:
        return HfApi().whoami()["name"]
    except Exception as e:
        sys.exit(f"error: not logged in to the Hugging Face Hub ({e}).\n"
                 f"       Run: HF_HOME={os.environ['HF_HOME']} hf auth login")


def push(repo_id: str, root: Path, public: bool = False, yes: bool = False, **kwargs) -> bool:
    """Push a local dataset folder to the Hub after confirmation. Returns True if pushed."""
    from huggingface_hub import HfApi

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    user = hub_user()
    exists = HfApi().repo_exists(repo_id, repo_type="dataset")
    info = read_info(root)
    state = "exists - files will be updated" if exists else f"new {'public' if public else 'private'} repo"
    print(f"Push      : {root}  ({info['total_episodes']} episodes, {info['total_frames']} frames)")
    print(f"Target    : https://huggingface.co/datasets/{repo_id}  ({state}), as {user}")
    if exists and public:
        print("note      : --public only applies to new repos; change visibility in the Hub settings.")
    if not confirm("Push?", yes):
        print("skipped push")
        return False
    LeRobotDataset(repo_id, root=root).push_to_hub(private=not public, **kwargs)
    print(f"Pushed: https://huggingface.co/datasets/{repo_id}")
    return True


def prepare_output(src_root: Path, out_root: Path, in_place: bool, yes: bool) -> Path | None:
    """Make room for an edited copy. Returns the folder to READ the source from, or None to skip.

    in_place: the source is moved to <name>_old (backup) and the result written at the original path.
    """
    if in_place:
        backup = src_root.with_name(src_root.name + "_old")
        if backup.exists():
            if not confirm(f"Backup {backup} already exists. Replace it?", yes):
                return None
            shutil.rmtree(backup)
        shutil.move(str(src_root), str(backup))
        return backup
    if out_root.exists():
        if not confirm(f"{out_root} already exists. Overwrite?", yes):
            return None
        shutil.rmtree(out_root)
    return src_root


def output_location(repo_id: str, root: Path, new_repo_id: str | None, suffix: str, in_place: bool):
    """Decide (out_repo_id, out_root) for an edit: in place, an explicit new id, or <name><suffix>."""
    if in_place:
        return repo_id, root
    if new_repo_id:
        if new_repo_id.count("/") != 1:
            sys.exit(f"error: --new_repo_id '{new_repo_id}' must look like <org>/<name>")
        return new_repo_id, LEROBOT_CACHE / new_repo_id
    return f"{repo_id}{suffix}", root.with_name(root.name + suffix)
