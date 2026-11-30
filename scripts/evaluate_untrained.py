"""Score the untrained starting model on the frozen validation questions.

The starting model is the pretrained Gemma 3 270M IT backbone with the candidate
head initialized exactly as training initializes it (seed 17). No update is
applied. Because the pretrained backbone is not random, this score is not the
same as picking a candidate uniformly at random. Other head seeds show how much
the untrained score depends on that one random head.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from gemmajev.interface import encode_games
from gemmajev.model import hidden_states
from gemmajev.observations import format_rows
from gemmajev.runtime import evaluate_arrays, load_model, metrics, project_path

ROOT = Path(__file__).resolve().parents[1]


@nnx.jit
def pooled(backbone, tokens, lengths):
    """Last valid token after the final norm, as DecisionModel pools it."""
    b, c, length = tokens.shape
    flat = lengths.reshape(-1)
    hidden = hidden_states(backbone, tokens.reshape(b * c, length), flat)
    return hidden[jnp.arange(b * c), flat - 1].astype(jnp.float32).reshape(b, c, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.json")
    parser.add_argument("--head-seeds", type=int, default=50)
    parser.add_argument("--output", default="runs/untrained.json")
    args = parser.parse_args()
    cfg = json.loads(project_path(args.config).read_text())
    folder = ROOT / "data" / cfg["dataset"]
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / "validation.jsonl"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest() == manifest["splits"]["validation"]["sha256"]
    )
    for name, expected in manifest["inputs_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    if args.head_seeds <= cfg["seed"]:
        parser.error(f"--head-seeds must exceed the training seed {cfg['seed']}")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    jax.config.update("jax_default_matmul_precision", "highest")
    model, tokenizer, mesh = load_model(cfg["seed"], cfg["model_name"], "chat")
    data = encode_games(
        format_rows(rows, cfg.get("observation_layout", "original")), tokenizer, cfg["max_length"]
    )
    tasks = np.array([r["task"] for r in rows])
    task_names = list(dict.fromkeys(tasks.tolist()))

    result = dict(
        status="completed",
        model=cfg["model_name"],
        head_seed=cfg["seed"],
        updates=0,
        dataset=cfg["dataset"],
        validation_sha256=manifest["splits"]["validation"]["sha256"],
        device=str(jax.devices()[0]),
        platform=platform.platform(),
        untrained={},
        head_seed_spread={},
    )
    with mesh:
        features = []
        for task in task_names:
            subset = {k: v[tasks == task] for k, v in data.items()}
            report, scores = evaluate_arrays(model, subset, batch_size=8)
            values = [
                json.loads(c)["value"] for c in rows[int(np.argmax(tasks == task))]["candidates"]
            ]
            assert all(
                [json.loads(c)["value"] for c in r["candidates"]] == values
                for r in rows
                if r["task"] == task
            )
            chosen = np.bincount(scores.argmax(-1), minlength=len(values))
            truth = np.bincount(subset["targets"], minlength=len(values))
            report["chosen"] = dict(zip(values, chosen.tolist(), strict=True))
            report["answers"] = dict(zip(values, truth.tolist(), strict=True))
            result["untrained"][task] = report
        for start in range(0, len(rows), 8):
            features.append(
                np.asarray(
                    pooled(
                        model.backbone,
                        data["tokens"][start : start + 8],
                        data["lengths"][start : start + 8],
                    )
                )
            )
    features = np.concatenate(features)
    accuracy = {task: [] for task in task_names}
    for seed in range(args.head_seeds):
        head = nnx.Linear(
            features.shape[-1], 1, use_bias=False, param_dtype=jnp.float32, rngs=nnx.Rngs(seed)
        )
        scores = features @ np.asarray(head.kernel.value)[:, 0]
        for task in accuracy:
            mask = tasks == task
            report = metrics(scores[mask], data["targets"][mask], data["candidate_mask"][mask])
            accuracy[task].append(report["accuracy"])
            if seed == cfg["seed"]:
                # The pooled path must agree with the model's own forward.
                assert abs(report["accuracy"] - result["untrained"][task]["accuracy"]) < 1e-9
    for task, values in accuracy.items():
        values = np.array(values)
        result["head_seed_spread"][task] = dict(
            seeds=args.head_seeds,
            mean=float(values.mean()),
            min=float(values.min()),
            max=float(values.max()),
        )
    output = project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                task: dict(
                    untrained=result["untrained"][task]["accuracy"],
                    **result["head_seed_spread"][task],
                )
                for task in accuracy
            }
        )
    )


if __name__ == "__main__":
    main()
