# Data and training

The model is Gemma 3 270M IT with a shared scalar candidate head. For each
question, the model encodes the state, question and each complete candidate
separately. The last valid token representation receives a scalar score. Masked
softmax and question-level cross entropy train the supplied-answer distribution.
The backbone and head are both trained in one Tunix run; this recipe does not use RL.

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
.venv/bin/python examples/prepare_mazes.py
.venv/bin/python scripts/prepare_navigation.py
.venv/bin/python scripts/prepare_combined.py
.venv/bin/python scripts/check_inputs.py --config configs/train.json
```

The fetcher pins NanoJev source to commit
`76fdfc9ecdca45a9bcef17991a07d3041a87685a` and checks the data release manifest.
Model revisions are pinned in [backbones.py](../gemmajev/backbones.py).

Training combines three kinds of questions:

| Question | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Maze movement: which direction at a junction | 1,322 | 196 | 193 |
| Maze open/blocked: is the adjacent cell open | 13,516 | 1,296 | 1,420 |
| ViZDoom action | 2,174 | 201 | Gameplay |

The movement question is described in the [movement recipe](navigation.md).

The open/blocked Maze set is newly generated, not the original NanoJev rows.
ViZDoom examples are the public expert labels. Open/blocked labels
come from visible adjacent cells, with rotated views and single-cell contrasts.
Training examples are sampled from whole maps, including boundaries and dead
ends. Validation and test maps are frozen first, and equivalent local patterns
under rotation/reflection are kept apart by the preparation script. Demo seeds
are excluded from these generated maps.

The open/blocked validation set separates maps and local pattern families, but its
50×50 loop-maze validation subset contains only one map. Treat reported accuracy
as a limited classification check, not a broad navigation benchmark.

## Train

In a **single-GPU environment**:

```bash
.venv/bin/python scripts/train.py --config configs/train.json --output runs/train
```

The run starts from pretrained Gemma and uses seed 17, 4,000 updates, batch size
8, learning rate 1e-5 and at most 512 tokens per candidate. Each batch holds
three movement questions (one from the demonstration maps), two open/blocked
questions and three ViZDoom questions.

Tunix's `PeftTrainer.with_loss_fn` accepts the candidate loss; the trainer manages
updates and checkpointing while the game interface remains outside it. The
script checks finite losses, records the batch schedule, hashes its inputs and
sources, and restores the saved checkpoint to check identical scores. Measured
summaries are under [results](results/). Hardware and floating-point differences
can affect a rerun.

To compare two checkpoints on the frozen open/blocked and ViZDoom questions:

```bash
.venv/bin/python scripts/evaluate.py \
  --reference runs/train --run runs/other \
  --output runs/evaluation
```
