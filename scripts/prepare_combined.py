"""Combine the prepared datasets into one training set.

Rows come from the expanded Maze set (four open/blocked questions per position)
and the movement set (one direction question at a junction, plus ViZDoom). The
two sets share the same 2,174 ViZDoom training rows, which are kept once. Local
open/blocked rows are relabeled task "maze_safety" so batching and evaluation keep
them apart from the movement question, which stays task "maze".
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAFETY = ROOT / "data/gemmajev-maze-v2"
MOVEMENT = ROOT / "data/gemmajev-navigation-v1"
OUTPUT = ROOT / "data/gemmajev-combined"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    inputs = [Path(__file__)]
    manifest = dict(
        sources=[str(p.relative_to(ROOT)) for p in (SAFETY, MOVEMENT)],
        demo_maps_in_training=True,
        splits={},
        inputs_sha256={},
    )
    for split in ("train", "validation", "test"):
        movement_path, safety_path = MOVEMENT / f"{split}.jsonl", SAFETY / f"{split}.jsonl"
        for path in (movement_path, safety_path):
            expected = json.loads((path.parent / "manifest.json").read_text())["splits"][split]
            assert sha256(path) == expected["sha256"], path
            inputs.append(path)
        movement, safety = read(movement_path), read(safety_path)
        doom = [r for r in movement if r["task"] == "basic"]
        assert doom == [r for r in safety if r["task"] == "basic"], split
        rows = [r for r in movement if r["task"] == "maze"]
        rows += [dict(r, task="maze_safety") for r in safety if r["task"] == "maze"]
        rows += doom
        assert {r["task"] for r in movement + safety} <= {"maze", "basic"}
        path = OUTPUT / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        counts = {
            task: sum(r["task"] == task for r in rows) for task in ("maze", "maze_safety", "basic")
        }
        manifest["splits"][split] = dict(questions=len(rows), tasks=counts, sha256=sha256(path))
    manifest["inputs_sha256"] = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["splits"]))


if __name__ == "__main__":
    main()
