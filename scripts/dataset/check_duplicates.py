"""Find duplicate / near-duplicate episodes within and across local LeRobot datasets,
optionally delete them and push the cleaned dataset(s) to the Hub.

Usage:
    python scripts/dataset/check_duplicates.py                                  # every cached dataset
    python scripts/dataset/check_duplicates.py BUasY3Phospo/all_real [more ...]  # Hub ids or local folders

Detection compares episodes by their action + observation.state trajectories (not video).
- Exact duplicates: identical arrays (hash match).
- Near duplicates: same shape and max abs difference <= --tol.

Deleting (nothing is deleted unless you pass one of these):
    --delete                 interactively pick, per duplicate group, which episodes to delete
    --auto                   delete all but the first copy of every duplicate inside one dataset
    --delete_episodes D:I .. delete specific episodes, e.g. all_real:12 all_real:45
    --include_cross          with --delete, also offer groups spanning several datasets
                             (these are usually expected, e.g. a merged dataset and its sources)

Output (default is non-destructive):
    cleaned copy is written next to the original as <name>_dedup  (repo id <org>/<name>_dedup)
    --suffix S               use a different suffix
    --in_place               overwrite the original instead (original kept as <name>_old)

Pushing:
    --push                   push each cleaned dataset to the Hub (asks first unless -y)
    --public                 make newly created Hub repos public (default private)
    -y / --yes               don't ask for confirmation
"""
import argparse
import glob
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import common  # noqa: F401  (sets HF_HOME before lerobot is imported)
from common import confirm, local_datasets, output_location, push, resolve

COLS = ["episode_index", "frame_index", "action", "observation.state"]


# ----------------------------------------------------------------------------- detection
def load_episodes(root: Path):
    files = sorted(glob.glob(str(root / "data" / "**" / "*.parquet"), recursive=True))
    if not files:
        return None
    df = pd.concat([pd.read_parquet(f, columns=COLS) for f in files]).sort_values(["episode_index", "frame_index"])
    out = {}
    for ep, g in df.groupby("episode_index"):
        traj = np.concatenate(
            [np.stack(g["action"].to_numpy()), np.stack(g["observation.state"].to_numpy())], axis=1
        ).astype(np.float32)
        out[(root.name, int(ep))] = traj
    return out


def fmt(key):
    return f"{key[0]}:{key[1]}"


def find_duplicates(eps, tol):
    """Return a list of duplicate groups; each group is (kind, [keys], max_diff)."""
    by_hash = defaultdict(list)
    for key, traj in eps.items():
        by_hash[hashlib.sha1(traj.tobytes() + str(traj.shape).encode()).hexdigest()].append(key)
    groups = [("exact", sorted(v), 0.0) for v in by_hash.values() if len(v) > 1]
    exact_pairs = {frozenset((a, b)) for _, g, _ in groups for a in g for b in g if a != b}

    by_shape = defaultdict(list)
    for key, traj in eps.items():
        by_shape[traj.shape].append(key)
    for group in by_shape.values():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if frozenset((a, b)) in exact_pairs:
                    continue
                d = float(np.abs(eps[a] - eps[b]).max())
                if d <= tol:
                    groups.append(("near", sorted([a, b]), d))
    return groups


def is_within(group):
    keys = group[1]
    return len({k[0] for k in keys}) < len(keys)


def report(groups, tol):
    exact = [g for g in groups if g[0] == "exact"]
    near = [g for g in groups if g[0] == "near"]
    print(f"Exact duplicate groups: {len(exact)}   Near duplicates (<= {tol}): {len(near)}\n")

    overlap = defaultdict(int)
    for _, keys, _ in groups:
        names = sorted({k[0] for k in keys})
        for i, x in enumerate(names):
            for y in names[i:]:
                if x != y or sum(k[0] == x for k in keys) > 1:
                    overlap[(x, y)] += 1
    if overlap:
        print("Shared episodes per dataset pair:")
        for (x, y), n in sorted(overlap.items(), key=lambda kv: -kv[1]):
            print(f"  {n:4d}  {f'{x} (internal)' if x == y else f'{x} <-> {y}'}")
        print()

    within = [g for g in groups if is_within(g)]
    if within:
        print("Duplicates INSIDE a single dataset:")
        for kind, keys, d in within:
            extra = f"  max_diff={d:.2e}" if kind == "near" else ""
            print(f"  {kind:5s}: {', '.join(fmt(k) for k in keys)}{extra}")
    else:
        print("No duplicates inside any single dataset.")
    print()


# ----------------------------------------------------------------------------- selection
def select_auto(groups):
    """Within each dataset, keep the lowest episode index of every duplicate group."""
    to_delete = set()
    for _, keys, _ in groups:
        by_ds = defaultdict(list)
        for k in keys:
            by_ds[k[0]].append(k)
        for ks in by_ds.values():
            to_delete.update(sorted(ks)[1:])
    return to_delete


def select_interactive(groups, include_cross):
    todo = [g for g in groups if include_cross or is_within(g)]
    if not todo:
        print("No duplicate groups to review" + ("" if include_cross else " (use --include_cross for cross-dataset ones)") + ".")
        return set()
    if not sys.stdin.isatty():
        print("note: stdin is not a terminal; reading answers from it.")
    print(f"Reviewing {len(todo)} duplicate group(s).")
    print("For each: enter numbers to delete (e.g. '2' or '2 3'), 'a' = keep only #1, Enter = skip, 'q' = stop.\n")
    to_delete = set()
    for gi, (kind, keys, d) in enumerate(todo, 1):
        extra = f", max_diff={d:.2e}" if kind == "near" else ""
        print(f"[{gi}/{len(todo)}] {kind} duplicate{extra}")
        for i, k in enumerate(keys, 1):
            print(f"   {i}. {fmt(k)}")
        while True:
            try:
                ans = input("   delete> ").strip().lower()
            except EOFError:
                ans = "q"
            if ans == "q":
                return to_delete
            if ans == "":
                break
            if ans == "a":
                to_delete.update(keys[1:])
                break
            try:
                picks = {int(x) for x in ans.replace(",", " ").split()}
            except ValueError:
                print("   ? enter numbers, 'a', Enter or 'q'")
                continue
            if not picks or not picks <= set(range(1, len(keys) + 1)):
                print(f"   ? numbers must be between 1 and {len(keys)}")
                continue
            if len(picks) == len(keys):
                print("   ? that would delete every copy - keep at least one")
                continue
            to_delete.update(keys[i - 1] for i in picks)
            break
    return to_delete


def parse_explicit(specs, eps):
    out = set()
    for s in specs:
        name, _, idx = s.rpartition(":")
        if not name or not idx.isdigit():
            sys.exit(f"error: bad episode spec '{s}', expected DATASET:INDEX (e.g. all_real:12)")
        key = (name, int(idx))
        if key not in eps:
            sys.exit(f"error: episode {s} not found among the loaded datasets")
        out.add(key)
    return out


# ----------------------------------------------------------------------------- apply
def apply_deletions(to_delete, roots, args):
    """Delete episodes per dataset. Returns list of (repo_id, output_dir) that were written."""
    from delete_episodes import delete

    per_ds = defaultdict(set)
    for name, idx in to_delete:
        per_ds[name].add(idx)

    plans = []
    for name, idxs in sorted(per_ds.items()):
        repo_id, root = resolve(roots[name])
        out_repo, out_root = output_location(repo_id, root, None, args.suffix, args.in_place)
        plans.append((repo_id, root, idxs, out_repo, out_root))

    print("Planned deletions:")
    for repo_id, root, idxs, out_repo, out_root in plans:
        where = f"in place (backup: {root.name}_old)" if args.in_place else f"-> {out_repo}"
        print(f"  {repo_id}: delete {len(idxs)} episode(s) {sorted(idxs)}  {where}")
    if not confirm("Apply?", args.yes):
        print("aborted - nothing changed")
        return []

    return [(out_repo, out_root) for repo_id, root, idxs, out_repo, out_root in plans
            if delete(repo_id, root, idxs, out_repo, out_root, args.in_place, args.yes)]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help="Hub ids or local folders (default: all cached datasets)")
    ap.add_argument("--tol", type=float, default=1e-3)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--delete", action="store_true", help="interactively choose duplicates to delete")
    mode.add_argument("--auto", action="store_true", help="delete all but first copy of within-dataset duplicates")
    mode.add_argument("--delete_episodes", nargs="+", metavar="DATASET:IDX", help="delete these specific episodes")
    ap.add_argument("--include_cross", action="store_true", help="with --delete, also review cross-dataset groups")
    ap.add_argument("--suffix", default="_dedup", help="suffix for the cleaned copy (default _dedup)")
    ap.add_argument("--in_place", action="store_true", help="overwrite the original (backup kept as <name>_old)")
    ap.add_argument("--push", action="store_true", help="push cleaned dataset(s) to the Hub")
    ap.add_argument("--public", action="store_true", help="new Hub repos are public (default private)")
    ap.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")
    args = ap.parse_args()

    if args.push and not (args.delete or args.auto or args.delete_episodes):
        sys.exit("error: --push needs --delete, --auto or --delete_episodes "
                 "(to push an unchanged dataset use push_dataset.py)")

    eps, roots = {}, {}
    for spec in args.datasets or local_datasets():
        _, root = resolve(spec)
        if not root.is_dir():
            print(f"skip {spec} (not in the local cache - run download_dataset.py first)")
            continue
        if root.name in roots:
            sys.exit(f"error: two datasets named '{root.name}' given; pass them in separate runs")
        loaded = load_episodes(root)
        if loaded is None:
            print(f"skip {root.name} (no data)")
            continue
        print(f"loaded {root.name}: {len(loaded)} episodes")
        eps.update(loaded)
        roots[root.name] = root
    print()

    groups = find_duplicates(eps, args.tol)
    report(groups, args.tol)

    if args.delete_episodes:
        to_delete = parse_explicit(args.delete_episodes, eps)
    elif args.auto:
        to_delete = select_auto(groups)
    elif args.delete:
        to_delete = select_interactive(groups, args.include_cross)
    else:
        return

    if not to_delete:
        print("Nothing selected for deletion.")
        return
    written = apply_deletions(to_delete, roots, args)
    if args.push:
        for out_repo, out_root in written:
            push(out_repo, out_root, public=args.public, yes=args.yes)


if __name__ == "__main__":
    main()
