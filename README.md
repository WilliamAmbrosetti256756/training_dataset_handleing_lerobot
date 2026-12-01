# SmolVLA training & dataset toolkit (LeRobot)

Scripts and instructions to **train robot policies** (SmolVLA and others) with [LeRobot](https://github.com/huggingface/lerobot) and to **manage the LeRobot datasets** they train on.

Tested with **LeRobot 0.4.4**, **PyTorch 2.10**, **Python 3.11** on Linux (NVIDIA GPU) and macOS (Apple Silicon).

| Part | What it covers |
|---|---|
| [**Setup**](#setup) | Install the environment, or move it to another machine with the lock files |
| [**Part 1: Training**](#part-1-training) | Start, monitor, resume and upload a training run |
| [**Part 2: Dataset handling**](#part-2-dataset-handling) | Inspect, download, clean, merge, rename and upload datasets |
| [Troubleshooting](#troubleshooting) | Common errors and how to fix them |

```text
.
├── README.md
├── setup.sh                     # builds .venv from the lock files
├── requirements.lock            # exact package versions, Linux + NVIDIA
├── requirements-mac.lock        # exact package versions, macOS
├── scripts/
│   ├── training/
│   │   ├── train.sh             # start a training run (GPU kernel or local NVIDIA GPU)
│   │   ├── resume.sh            # continue a run from a checkpoint
│   │   ├── train_mac.sh         # start a training run on a Mac (MPS)
│   │   └── gpu_check.ipynb      # check which GPUs are visible
│   └── dataset/
│       ├── dataset_info.py      # list / inspect datasets, check if they can be merged
│       ├── download_dataset.py  # download datasets from the Hub
│       ├── check_duplicates.py  # find (and remove) duplicate episodes
│       ├── delete_episodes.py   # remove bad episodes
│       ├── merge_datasets.py    # merge datasets, with safety checks
│       ├── rename_camera.py     # rename camera keys inside a dataset
│       ├── set_robot_type.py    # change a dataset's robot_type
│       ├── push_dataset.py      # upload a local dataset to the Hub
│       └── common.py            # shared helpers (not run directly)
├── .hf/                         # Hugging Face token + dataset cache   (not copied, not committed)
├── outputs/train/<run>/         # checkpoints of each training run     (not committed)
└── .env                         # WANDB_API_KEY                        (secret, not committed)
```

> All commands below are run from the project folder with the environment active:
> `cd <project folder> && source .venv/bin/activate`

---

## Setup

### Quick start on a new machine

1. **Copy the project** (the code, without the environment). From the old machine:

   ```bash
   rsync -av --exclude .venv --exclude .uv --exclude ffmpeg --exclude .cache \
         --exclude .env --exclude .hf --exclude outputs \
         /workspace/  user@new-machine:~/lerobot-project/
   ```

   Or copy just `README.md`, `setup.sh`, `requirements*.lock` and `scripts/` any other way (USB, git, zip).

2. **Install the system tools:**

   | | Linux (NVIDIA GPU) | macOS (Apple Silicon) |
   |---|---|---|
   | Python 3.11 | `sudo apt install python3.11 python3.11-venv` | `brew install python@3.11` |
   | FFmpeg (video decoding) | `sudo apt install ffmpeg` | `brew install ffmpeg` |
   | GPU driver | `nvidia-smi` must list your GPU | nothing needed |

   Alternative for Python: install [`uv`](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`). `setup.sh` uses it to download Python 3.11 automatically, and it installs packages much faster.

3. **Build the environment:**

   ```bash
   cd ~/lerobot-project
   bash setup.sh
   ```

   This creates `.venv`, installs the exact versions from the lock file for your OS, and makes `source .venv/bin/activate` also set `HF_HOME=<project>/.hf` and load `.env`. It ends with a check that prints the LeRobot/PyTorch versions and whether a GPU is visible. Run `bash setup.sh --recreate` to rebuild from scratch.

4. **Log in:**

   ```bash
   source .venv/bin/activate
   hf auth login                     # Hugging Face token with WRITE access (saved in .hf/)
   printf 'export WANDB_API_KEY=%s\n' '<your_wandb_key>' > .env && chmod 600 .env   # optional, https://wandb.ai/authorize
   ```

   For an organization, your account needs the **write** role there to push to repos you didn't create yourself.

5. **Check it works:**

   ```bash
   python scripts/dataset/dataset_info.py BUasY3Phospo/white_lion   # fetches metadata from the Hub
   ```

### What to copy, and what not

| Item | Copy? | Notes |
|---|---|---|
| `scripts/`, `README.md`, `setup.sh`, `requirements*.lock` | **Yes** | This is the project itself. |
| `.venv/`, `.uv/`, `ffmpeg/` | **No** | Machine-specific; rebuilt by `setup.sh`. |
| `.env`, `.hf/token` | **No** | Secrets. Log in again on the new machine (step 4). |
| `.hf/lerobot/` (dataset cache) | Optional | Saves re-downloading. Datasets that exist **only locally** (never pushed) must be copied or pushed first, e.g. `rsync -av /workspace/.hf/lerobot/ new:~/lerobot-project/.hf/lerobot/` |
| `outputs/train/<run>/` | Optional | Only needed to **resume** a run there. Finished models are already on the Hub. |

### Installing by hand (without `setup.sh`)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock          # macOS: requirements-mac.lock
echo "export HF_HOME=$PWD/.hf" >> .venv/bin/activate && source .venv/bin/activate
```

On Linux, `torch==2.10.0` from PyPI is already the CUDA 12.8 build (the `nvidia-*` packages in the lock file); no extra index URL is needed.

### Updating the lock files

After installing or upgrading packages, save the new exact versions so other machines get the same setup:

```bash
pip freeze --exclude-editable > requirements.lock          # on Linux
pip freeze --exclude-editable > requirements-mac.lock      # on a Mac
```

### GPU-kernel workspace only: one-time setup

The `/workspace` machine has no GPU itself; `gpu run -k <size> <command>` runs a command on a GPU kernel that sees `/workspace` but **not** `/root`, `/lib`, etc. The training scripts handle this automatically, as long as:

```bash
# FFmpeg inside /workspace, so videos can be decoded on the kernel
/opt/conda/bin/conda create -y -p /workspace/ffmpeg -c conda-forge --override-channels "ffmpeg=7"
# HF token + datasets inside /workspace (setup.sh already sets HF_HOME=/workspace/.hf)
hf auth login
```

---

## Part 1: Training

### 1.1 Before you start

1. **Logged in?** `hf auth whoami` should print your user. W&B key in `.env` if you want logging.
2. **Which cameras does the dataset have?** SmolVLA expects `camera1`, `camera2`, `camera3`, so the dataset's camera names are mapped to those (the `RENAME_MAP` setting):

   ```bash
   python scripts/dataset/dataset_info.py BUasY3Phospo/all_real_merged
   # dataset                       episodes  frames  ...  cameras
   # BUasY3Phospo/all_real_merged  415       160562  ...  top,wrist
   ```

   All current datasets use `top` + `wrist`, which is the default map (`top → camera1`, `wrist → camera2`).

### 1.2 Start a training run

Open [scripts/training/train.sh](scripts/training/train.sh), adjust the settings block at the top, then run:

```bash
bash scripts/training/train.sh
```

Or leave the file alone and override settings on the command line:

```bash
DATASET=BUasY3Phospo/quality RUN_NAME=smolvla__quality STEPS=30000 bash scripts/training/train.sh
```

| Setting | Default | Meaning |
|---|---|---|
| `DATASET` | `BUasY3Phospo/all_real_merged` | Hub id of the dataset to train on |
| `RUN_NAME` | `smolvla__all_real_merged` | Run name: local folder `outputs/train/<RUN_NAME>` and W&B run name |
| `POLICY_REPO` | `BUasY3Phospo/<RUN_NAME>` | Hub repo the finished model is pushed to (private) |
| `BASE_MODEL` | `lerobot/smolvla_base` | Pretrained model to fine-tune |
| `STEPS` | `35000` | Total training steps |
| `BATCH_SIZE` | `32` | Samples per step. Lower to 16 or 8 on *CUDA out of memory* |
| `NUM_WORKERS` | `8` | Data-loading processes |
| `SAVE_FREQ` | `5000` | Save a checkpoint every N steps |
| `KERNEL` | `20g` | GPU-kernel size on the workspace (`4g`, `8g`, `12g`, `20g`, `full`) |
| `WANDB` | `true` | Log to Weights & Biases |
| `RENAME_MAP` | `top→camera1, wrist→camera2` | Dataset camera names → policy camera names (JSON) |

Extra `lerobot-train` flags can be appended: `bash scripts/training/train.sh --policy.use_amp=true`.
Check the full command without starting anything: `DRY_RUN=1 bash scripts/training/train.sh`.

The script uses `gpu run` when it exists (the workspace) and otherwise trains directly on the local NVIDIA GPU.

> **Long runs:** start them inside `tmux` (`tmux new -s train`, detach with `Ctrl-b d`, back with `tmux attach -t train`). The GPU kernel stops when the terminal closes or after 2 hours without work.

### 1.3 While it runs

- **Progress:** loss and learning rate in the terminal, and on [wandb.ai](https://wandb.ai) (project `lerobot`) if enabled.
- **Checkpoints:** `outputs/train/<RUN_NAME>/checkpoints/005000`, `010000`, … and `last` (always the newest).
- **At the end** the final model is pushed to `POLICY_REPO` on the Hub. Intermediate checkpoints stay local.

### 1.4 Resume a run

Continue an interrupted run, with exactly the same settings, from its newest checkpoint:

```bash
bash scripts/training/resume.sh smolvla__all_real
```

| Goal | Command |
|---|---|
| Resume from the newest checkpoint | `bash scripts/training/resume.sh smolvla__all_real` |
| Resume from a specific checkpoint | `bash scripts/training/resume.sh smolvla__all_real 015000` |
| Train longer than planned | `bash scripts/training/resume.sh smolvla__all_real --steps=50000` |
| Change a setting (e.g. batch size) | `bash scripts/training/resume.sh smolvla__all_real --batch_size=16` |
| List runs | `bash scripts/training/resume.sh` (no arguments) |
| Check the command without starting | `DRY_RUN=1 bash scripts/training/resume.sh smolvla__all_real` |

What resuming restores: model weights, optimizer, learning-rate schedule, random state and the step counter; logging continues in the **same W&B run**. All other settings (dataset, batch size, rename map, push target, …) are read from the checkpoint's `train_config.json`, so don't pass them again.

> **Changing the batch size mid-run** works, but: a larger batch needs more GPU memory, each remaining step then sees more data (longer, and more epochs), the learning rate is not rescaled, and the W&B loss curve gets a visible jump at the resume step.

### 1.5 Upload a checkpoint by hand

To share an intermediate checkpoint (e.g. to test it on the robot before training finishes):

```bash
hf upload BUasY3Phospo/smolvla__all_real_15k outputs/train/smolvla__all_real/checkpoints/015000/pretrained_model --private
```

### 1.6 Training on a Mac

```bash
bash scripts/training/train_mac.sh
```

Same settings as `train.sh` (default batch size 8 for 24 GB unified memory). It runs on Apple's MPS backend and keeps the Mac awake with `caffeinate`. Resume a Mac run with:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 bash scripts/training/resume.sh <run> --policy.device=mps
```

### 1.7 Other policies and `lerobot-train` options

`train.sh` covers SmolVLA. For other policies, call `lerobot-train` directly (`lerobot-train --help` lists everything):

```bash
# π0.5 fine-tune (needs: pip install "lerobot[transformers-dep]==0.4.4", and the PaliGemma license accepted on the Hub)
lerobot-train --dataset.repo_id=BUasY3Phospo/quality --policy.path=lerobot/pi05_base \
  --policy.device=cuda --policy.repo_id=BUasY3Phospo/pi05_quality \
  --output_dir=outputs/train/pi05_quality --steps=30000 --batch_size=16

# ACT from scratch
lerobot-train --dataset.repo_id=BUasY3Phospo/quality --policy.type=act \
  --policy.device=cuda --policy.repo_id=BUasY3Phospo/act_quality --output_dir=outputs/train/act_quality

# Multiple GPUs (batch size is per GPU)
accelerate launch --multi_gpu --num_processes=4 $(which lerobot-train) <same flags>
```

| Flag | Meaning |
|---|---|
| `--policy.path` / `--policy.type` | Fine-tune a pretrained model / train an architecture from scratch (`act`, `diffusion`, `smolvla`, `pi0`, `pi05`, …). Use one. |
| `--policy.push_to_hub=false` | Don't upload at the end (then `--policy.repo_id` is not needed) |
| `--policy.use_amp=true` | Mixed precision: less memory, faster |
| `--peft.method_type=LORA` | LoRA fine-tuning (needs `lerobot[peft]`), much less memory |
| `--dataset.video_backend=pyav` | Decode videos without FFmpeg libraries |
| `--log_freq`, `--seed` | Logging interval, random seed |

---

## Part 2: Dataset handling

### 2.1 Overview

Every dataset script accepts a **Hub id** (`BUasY3Phospo/quality`) or a **local folder** (`.hf/lerobot/BUasY3Phospo/quality`). Local copies live in the cache `.hf/lerobot/<org>/<name>/`. Every script has `--help`.

| I want to… | Use |
|---|---|
| See which datasets I have, their size, cameras and tasks | [`dataset_info.py`](#22-inspect-datasets) |
| Download a dataset (or refresh / get an older version) | [`download_dataset.py`](#23-download-datasets) |
| Find episodes that appear twice | [`check_duplicates.py`](#24-find-and-remove-duplicate-episodes) |
| Remove bad or too-short episodes | [`delete_episodes.py`](#25-delete-episodes) |
| Combine several datasets into one | [`merge_datasets.py`](#26-merge-datasets) |
| Rename cameras (e.g. `teacher` → `top`) | [`rename_camera.py`](#27-rename-cameras) |
| Fix a different `robot_type` before merging | [`set_robot_type.py`](#28-change-the-robot-type) |
| Upload a local dataset | [`push_dataset.py`](#29-upload-a-dataset) |
| Split, remove a camera, change task text, watch episodes | [LeRobot's own tools](#210-other-edits-with-lerobots-tools) |

**Safe by default.** Scripts that change data never touch the original unless you pass `--in_place` (which still keeps a `<name>_old` backup). They show what they will do and ask before deleting, overwriting or pushing; `-y` skips the questions. New Hub repos are **private** unless you pass `--public`.

**Typical cleanup workflow:**

```bash
python scripts/dataset/download_dataset.py BUasY3Phospo/quality                   # 1. get it
python scripts/dataset/dataset_info.py BUasY3Phospo/quality --episodes            # 2. look at it
python scripts/dataset/check_duplicates.py BUasY3Phospo/quality                   # 3. duplicates?
python scripts/dataset/delete_episodes.py BUasY3Phospo/quality --episodes 4 17 --push   # 4. clean + upload
```

### 2.2 Inspect datasets

```bash
python scripts/dataset/dataset_info.py                                   # all cached datasets, as a table
python scripts/dataset/dataset_info.py BUasY3Phospo/quality --features   # keys, dtypes and shapes
python scripts/dataset/dataset_info.py BUasY3Phospo/quality --episodes   # every episode: length + task
python scripts/dataset/dataset_info.py BUasY3Phospo/kitkat BUasY3Phospo/quality --compare   # can they be merged?
```

A Hub id that is not cached is fetched as metadata only (a few KB). `--compare` checks fps, `robot_type` and features against the first dataset and names the script that fixes each difference.

### 2.3 Download datasets

```bash
python scripts/dataset/download_dataset.py BUasY3Phospo/quality BUasY3Phospo/white_lion
```

| Option | Effect |
|---|---|
| `--refresh` | Delete the cached copy and download again (the Hub version changed, e.g. after a rename by someone else) |
| `--revision <tag>` | Download an older tagged version, e.g. `pre-rename` |
| `--no_videos` | Data + metadata only; enough for inspecting / duplicate checks, not for training |

Training downloads datasets automatically; downloading first is useful before working offline or editing locally.

### 2.4 Find and remove duplicate episodes

Compares the joint trajectories (`action` + `observation.state`) of every episode. Exact copies and near-copies (max difference ≤ `--tol`, default `1e-3`) are reported.

```bash
python scripts/dataset/check_duplicates.py                          # all cached datasets
python scripts/dataset/check_duplicates.py BUasY3Phospo/all_real    # one dataset
```

The report shows duplicates **inside** a dataset (a problem) and episodes **shared between** datasets (normal for a merged dataset and its sources, e.g. `all_real` contains all of `quality`).

To remove duplicates:

| Option | Effect |
|---|---|
| `--auto` | Delete all but the first copy of every duplicate inside a dataset |
| `--delete` | Go through the groups one by one: type `2` / `2 3` to delete, `a` keep only #1, Enter skip, `q` stop |
| `--include_cross` | With `--delete`: also offer episodes shared between datasets |
| `--delete_episodes all_real:12 all_real:45` | Delete exactly these episodes |
| `--suffix _dedup` | Name of the cleaned copy: `<name>_dedup` (default) |
| `--in_place` | Replace the original instead (backup kept as `<name>_old`) |
| `--push` / `--public` | Upload the cleaned dataset(s) / make new repos public |

Example: `python scripts/dataset/check_duplicates.py BUasY3Phospo/all_real --auto --push`

### 2.5 Delete episodes

Remove failed recordings or episodes that are too short. Find the indices with `dataset_info.py <dataset> --episodes`.

```bash
python scripts/dataset/delete_episodes.py BUasY3Phospo/quality --episodes 3 17 20-25
python scripts/dataset/delete_episodes.py BUasY3Phospo/quality --shorter_than 3        # under 3 seconds
python scripts/dataset/delete_episodes.py BUasY3Phospo/quality --episodes 3 --in_place --push
```

| Option | Effect |
|---|---|
| `--episodes` | Indices and ranges, e.g. `3 17 20-25` |
| `--shorter_than SEC` | Also delete episodes shorter than SEC seconds |
| `--new_repo_id` | Name of the result (default `<name>_clean`, set with `--suffix`) |
| `--in_place` | Replace the original (backup kept as `<name>_old`) |
| `--push` / `--public` | Upload the result / make a new repo public |

Remaining episodes are renumbered from 0. Videos are re-encoded, so expect a few minutes for large datasets.

### 2.6 Merge datasets

```bash
python scripts/dataset/merge_datasets.py BUasY3Phospo/quality BUasY3Phospo/candy_pick_merged \
    --output_repo_id BUasY3Phospo/all_real_v2 --push
```

**Inputs with different camera names or robot types** can be harmonized during the merge, without changing the input datasets:

```bash
python scripts/dataset/merge_datasets.py BUasY3Phospo/scripted_twin_accurate_candy \
    BUasY3Phospo/candy_pick_sim BUasY3Phospo/joy_sim --output_repo_id BUasY3Phospo/sim_scripted_joy \
    --rename '{"observation.images.teacher": "observation.images.top", "observation.images.student": "observation.images.wrist"}' \
    --robot_type so100 --push
```

| Option | Effect |
|---|---|
| `--rename` | JSON map of camera keys to rename, applied to every input that has them. `teacher` = `top`, `student` = `wrist` |
| `--robot_type` | Set this `robot_type` on every input (`so100` matches the real-robot datasets) |
| `--allow_duplicates` / `--skip_duplicate_check` | Merge even if inputs share episodes / skip that check |
| `--push` / `--public` / `-y` | Upload the result / make a new repo public / don't ask |

What happens, in order:

1. **Metadata check, before any big download:** same `fps`, `robot_type` and features (camera names, shapes, joint names, video settings, exactly as LeRobot requires), after applying `--rename` / `--robot_type`. If something still differs, it says what and how to fix it, and stops.
2. **Download** of inputs that aren't cached.
3. **Harmonize** inputs that need renaming in a temporary copy (videos are hard-linked: fast, no extra disk space, originals untouched).
4. **No overlap:** no episode may be in two inputs. This catches e.g. merging `all_real` with `quality` (already inside it).
5. **Merge,** with episodes numbered in the order the datasets are given, then push if asked.

A different `fps` or resolution can't be fixed this way; an extra camera can be dropped with [`remove_feature`](#210-other-edits-with-lerobots-tools) first.

**How the current datasets relate** (from `check_duplicates.py`):

```text
quality (180)          = kitkat (60) + white_lion (60) + maoam_stripes_color_mix (60)
candy_pick_merged      = candy_pick (77) + candy_pick_2 (78)
all_real (337)         = candy_pick + maoam_bloxx_color_mix (80) + quality
all_real_merged (415)  = all_real + candy_pick_2           ← all real episodes, no duplicates
candy_pick_sim (152)   = simulation, separate
```

### 2.7 Rename cameras

Change camera keys inside a dataset, e.g. so datasets share the same names before a merge.

> Only need the names to match a pretrained policy? You don't have to change the dataset: use `RENAME_MAP` in `train.sh` ([1.2](#12-start-a-training-run)).

```bash
# Separate renamed copy (original untouched)
python scripts/dataset/rename_camera.py --repo_id BUasY3Phospo/kitkat --new_repo_id BUasY3Phospo/kitkat_renamed \
    --rename '{"observation.images.teacher": "observation.images.top", "observation.images.student": "observation.images.wrist"}' \
    --push --private

# New version of the same Hub repo (old version stays loadable under the tag)
python scripts/dataset/rename_camera.py --repo_id BUasY3Phospo/kitkat \
    --rename '{"observation.images.teacher": "observation.images.top"}' --push --backup_tag pre-rename
```

| Option | Effect |
|---|---|
| `--rename` | JSON map `{"<old key>": "<new key>"}`, in **single quotes** |
| `--new_repo_id` | Write a renamed copy; omit to rename in place |
| `--push` / `--private` | Upload / make a new repo private |
| `--backup_tag` | In-place push: tag the current Hub version first (load it later with `LeRobotDataset(id, revision="<tag>")`) |
| `--root` | Source folder, if not in the cache |

The renamed copy must load and decode a frame before anything is replaced or pushed. In-place pushes also delete the old `videos/<old_key>/` folders on the Hub.

### 2.8 Change the robot type

Merging refuses datasets with different `robot_type` (e.g. `so_follower` vs `so100`). This changes only `meta/info.json` and the dataset card, no data or videos:

```bash
python scripts/dataset/set_robot_type.py --repo_ids BUasY3Phospo/kitkat BUasY3Phospo/candy_pick_sim --robot_type so100
python scripts/dataset/set_robot_type.py --repo_ids BUasY3Phospo/kitkat --robot_type so100 --push --backup_tag pre-robot-type
```

### 2.9 Upload a dataset

```bash
python scripts/dataset/push_dataset.py BUasY3Phospo/all_real_merged
```

| Option | Effect |
|---|---|
| `--repo_id` | Upload under another name (default: the local `<org>/<name>`) |
| `--public` | Make a **new** repo public (existing repos: change visibility in the Hub settings) |
| `--backup_tag` | Tag the current Hub version before overwriting it |
| `--tags` | Extra tags for the dataset card |
| `--large` | Resumable chunked upload, for big datasets or unstable connections |
| `--no_videos` / `--branch` | Skip videos / push to a branch |

It refuses empty datasets, shows the episode count, target and visibility, and asks before uploading. Re-pushing only uploads changed files.

### 2.10 Other edits with LeRobot's tools

LeRobot ships `lerobot-edit-dataset` and `lerobot-dataset-viz` for edits the scripts above don't cover. They use the cache in `.hf/lerobot` (via `HF_HOME`).

```bash
# Split into train/val datasets (creates <name>_train and <name>_val)
lerobot-edit-dataset --repo_id BUasY3Phospo/quality --operation.type split \
    --operation.splits '{"train": 0.9, "val": 0.1}'

# Remove a camera (e.g. before merging with a dataset that doesn't have it)
lerobot-edit-dataset --repo_id BUasY3Phospo/quality --new_repo_id BUasY3Phospo/quality_no_wrist \
    --operation.type remove_feature --operation.feature_names "['observation.images.wrist']"

# Change the task text (in place) for all episodes, or per episode
lerobot-edit-dataset --repo_id BUasY3Phospo/white_lion --operation.type modify_tasks \
    --operation.new_task "Pick up the white lion and place it in the other bowl"
lerobot-edit-dataset --repo_id BUasY3Phospo/white_lion --operation.type modify_tasks \
    --operation.episode_tasks '{"0": "pick up the lion", "1": "pick up the lion"}'

# Watch an episode (cameras + joint plots) in the Rerun viewer
lerobot-dataset-viz --repo-id BUasY3Phospo/quality --episode-index 0
```

Notes: without `--new_repo_id`, edits replace the dataset (backup `<name>_old`). Their `--push_to_hub=true` creates **public** repos, so upload with `push_dataset.py` instead for private ones.

### 2.11 Good to know

- **Versions on the Hub.** LeRobot loads the `v3.0` tag of a dataset. Every push is a commit, so older versions are under *Files and versions → History*; a `--backup_tag` makes one loadable by name.
- **Stale copies.** Other machines keep their cached copy after the Hub version changes. Refresh with `download_dataset.py <id> --refresh`.
- **Models follow the data.** A model trained on old camera names expects those names; use `RENAME_MAP` or retrain after renaming.
- **Permissions.** `403 Forbidden … pass create_pr=1` means your org role is *contributor*: you can only push to repos you created. Check with
  `python -c "from huggingface_hub import whoami; print([(o['name'], o['roleInOrg']) for o in whoami()['orgs']])"`

---

## Troubleshooting

### Training

| Problem | Fix |
|---|---|
| `Output directory … already exists` | Resume it with `resume.sh <run>`, or pick a new `RUN_NAME` |
| CUDA out of memory | Lower `BATCH_SIZE`, add `--policy.use_amp=true`, or use a bigger `KERNEL` |
| Feature/key mismatch, e.g. `observation.images.camera1` missing | Dataset camera names differ: fix `RENAME_MAP` ([1.1](#11-before-you-start)) |
| `torch.cuda.is_available()` is `False` on your own machine | Check `nvidia-smi`; rebuild with `bash setup.sh --recreate` |
| Training slow, GPU idle | Raise `NUM_WORKERS`; download the dataset first |
| `401` / `403` on PaliGemma (π0 / π0.5) | Accept the model license on the Hub with the same account |

### GPU kernel (workspace)

| Error | Cause and fix |
|---|---|
| `gpu: cannot start lerobot-train: No such file or directory` | The kernel doesn't activate the venv. Use the scripts (they call `.venv/bin/lerobot-train` by full path) |
| `401 … Repository Not Found` | The kernel can't see the HF token: it must be in `/workspace/.hf` (`hf auth login` with the venv active). A dataset that was never pushed must be in `/workspace/.hf/lerobot` |
| `OSError: libavutil.so…: cannot open shared object file` | No FFmpeg on the kernel: do the [one-time setup](#gpu-kernel-workspace-only-one-time-setup), or add `--dataset.video_backend=pyav` |
| W&B asks to log in | Put `export WANDB_API_KEY=…` in `/workspace/.env` |

### Datasets

| Problem | Fix |
|---|---|
| Merge says inputs are not compatible | Add `--rename` / `--robot_type` to the merge command ([2.6](#26-merge-datasets)) |
| `not in the local cache` | `download_dataset.py <id>` first |
| `not found on the Hub (or no access)` | Wrong name, private repo of another org, or the dataset only exists locally on another machine |
| Video decoding errors | Install FFmpeg (see [Setup](#quick-start-on-a-new-machine)), or `--dataset.video_backend=pyav` |
