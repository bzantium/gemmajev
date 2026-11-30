# Data and training

This guide builds the base local-safety checkpoint with Gemma 3 270M IT with a shared scalar candidate head.
For each question, the model encodes the state, question and each complete
candidate separately. The last valid token representation receives a scalar
score. Masked softmax and question-level cross entropy train the supplied-answer
distribution. The backbone and head are both trained; this recipe does not use RL.

The three-maze recording uses a continuation of this checkpoint. Follow the
[movement recipe](navigation.md) after completing this guide. That recipe has a
different Maze question and includes the demonstration maps in training.

## Prepare the inputs

Use Python 3.12 on Linux. From the repository root:

```bash
source scripts/env.sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/cuda.lock.txt
.venv/bin/python -m pip install -e '.[dev,games,demo]'
.venv/bin/python scripts/fetch_resources.py
.venv/bin/python scripts/download_model.py --model gemma-3-270m-it
```

The Gemma download requires Hugging Face access under the model's terms.
Authenticate through your environment. The CUDA lock records the tested training
environment; Mac inference has a separate [MLX setup](mlx.md).

Prepare and check the data:

```bash
source scripts/env.sh
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/prepare_maze_data.py
.venv/bin/python scripts/check_inputs.py --config configs/baseline.json
.venv/bin/python scripts/check_inputs.py --config configs/maze-expanded.json
```

The fetcher pins NanoJev source to commit
`76fdfc9ecdca45a9bcef17991a07d3041a87685a` and checks the data release manifest.
Model revisions are pinned in [backbones.py](../gemmajev/backbones.py).

| Dataset | Train | Validation | Test |
| --- | --- | --- | --- |
| Original | 1,516 Maze + 2,174 ViZDoom | 496 Maze + 201 ViZDoom | Separate gameplay demos |
| Expanded | 13,516 Maze + 2,174 ViZDoom | 1,296 Maze + 201 ViZDoom | 1,420 Maze |

The expanded Maze set is newly generated; it is not the original 1,516 rows
concatenated with an extra 12,000. ViZDoom examples are preserved. Maze labels
come from visible adjacent cells, with rotated views and single-cell contrasts.
Training examples are sampled from whole maps, including boundaries and dead
ends. Validation and test maps are frozen first, and equivalent local patterns
under rotation/reflection are kept apart by the preparation script. Demo seeds
are excluded from these generated maps.

The original validation set contains correlated questions and local patterns
shared with its training set. The expanded split improves separation, but its
50×50 loop-maze validation subset contains only one map. Treat reported accuracy
as a limited classification check, not a broad navigation benchmark.

## Train with one command

After the setup above, this prepares every dataset, checks the inputs and runs
all five training configs in order, in a **single-GPU environment**:

```bash
scripts/train_all.sh
```

The result, `runs/navigation-rehearsal`, is the released movement model. A run
that already has `result.json` is skipped, so the command can be repeated after
an interruption. The sections below describe each step.

## Restore the selected training lineage

All runs use seed 17, batch size 8 and a maximum of 512 tokens per candidate.
To run the base steps by hand, use a fresh output folder for each:

```bash
.venv/bin/python scripts/train.py \
  --config configs/baseline.json --output runs/baseline
.venv/bin/python scripts/train.py \
  --config configs/maze-warmup.json --output runs/maze-warmup
.venv/bin/python scripts/train.py \
  --config configs/maze-expanded.json --output runs/maze-expanded
```

| Config | Parent | Updates | Learning rate | Questions per batch |
| --- | --- | ---: | ---: | --- |
| [baseline](../configs/baseline.json) | Pretrained Gemma | 800 | 1e-5 | 4 Maze + 4 ViZDoom |
| [maze-warmup](../configs/maze-warmup.json) | Baseline | 240 | 1e-4 | 8 Maze, first 64 training questions |
| [maze-expanded](../configs/maze-expanded.json) | Warmup | 1,600 | 1e-5 | 4 expanded Maze + 4 ViZDoom |

The warmup began as a small training-set fit check. It is part of the selected
checkpoint's ancestry, so it is retained here for reproducibility. Its training
accuracy is not a performance result. Total ancestry is 2,640 updates. The last
run samples 6,400 Maze questions from the larger prepared pool.

Tunix's `PeftTrainer.with_loss_fn` accepts the candidate loss; the trainer manages
updates and checkpointing while the game interface remains outside it. The
script checks finite losses, records the batch schedule, hashes its inputs and
sources, and restores the saved checkpoint to check identical scores.
Historical measured summaries are under [results](results/). Hardware and
floating-point differences can affect a rerun.

To compare the baseline and continued model on frozen questions:

```bash
.venv/bin/python scripts/evaluate.py \
  --reference runs/baseline --run runs/maze-expanded \
  --output runs/evaluation
```
