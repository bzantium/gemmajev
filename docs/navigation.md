# Maze navigation with memory

The movement question asks for the next direction at a junction. The model
sees a 5×5 window, the goal offset, previous move and directional visit/attempt
history. It scores north, east, south and west.

The controller derives legal directions from the visible window and excludes
already explored branches. Gemma ranks the available passages at junctions. A
DFS stack handles required backtracking; forced single-direction moves do not
invoke the model. This controller differs from the original open/blocked demo.

## Data

The three demonstration maps **are included in training**. Recordings on these
maps are demonstrations of fitted behavior, not evidence of unseen-map performance.
Four separate 50×50 maps are reserved for validation and four more for gameplay
testing. The test maps do not supply training examples.

The movement data contains 1,322 examples: 441 from the demo maps and 881 from
20 generated maps. It is trained together with the open/blocked Maze and ViZDoom
questions; see [data and training](training.md).

An offline teacher uses the full map to label useful directions. Occasional
off-route moves expose recovery states. **The teacher's map and distance values
are not included in model inputs or available to the inference controller.**
Question accuracy alone does not establish efficient navigation under partial
observability; complete rollouts are evaluated separately.

## Run the movement controller

```bash
.venv/bin/python examples/navigate.py \
  --model runs/train \
  --cases data/gemmajev-navigation-v1/train-maps.jsonl --scope demo_fit \
  --output runs/navigation-eval/demo
.venv/bin/python examples/navigate.py \
  --model runs/train \
  --cases data/gemmajev-navigation-v1/test-maps.jsonl \
  --output runs/navigation-eval/test
```

To compare two checkpoints, run both and pass the two output folders to
`tools/compare_mazes.py --reference ... --candidate ... --output ...`.

Reports distinguish model calls, forced moves and cases where the controller
masks an unavailable top-ranked action. Every trajectory is replayed against the
environment. No cached answer is reused solely because coordinates match: the
visit history changes the input.

For Mac inference, export the checkpoint using `scripts/export_mlx.py`, then
use `examples/navigate.py --backend mlx --model artifacts/gemmajev-mlx` with the
same case/output arguments. See [MLX setup](mlx.md).

## Results

On the same frozen questions, before training (pretrained Gemma with the
seed-17 head and no updates) and the published model:

| Task | Before training | Published model |
| --- | ---: | ---: |
| Maze next direction, 196 questions | 23.0% | 70.4% |
| ViZDoom expert action, 201 questions | 39.3% | 90.0% |

Before training, the model gives the same answer to every question. See
[results](results.md#movement-model).

The Maze task here is next-direction selection, not the original open/blocked
Boolean task. Their accuracies should not be compared directly. ViZDoom's README
case succeeds: 13 decisions, 49 ticks and one shot. Each
recorded episode replayed without an environment mismatch.

With the **same exploration controller**, compared with an earlier checkpoint
trained on the open/blocked question and ViZDoom only:

| Demonstration seed | Earlier checkpoint attempts | Movement model attempts |
| --- | ---: | ---: |
| 2026121201 | 756 | 226 |
| 2026121202 | 729 | 131 |
| 2026121203 | 1,856 | 200 |

All three finish, with no collisions. The original controller's recordings used
627 / 401 / 751 attempts. Comparing with those videos mixes a controller change
with training; the table above isolates the model change. Legal-action
masking prevents wall collisions, and the DFS stack supplies backtracking. Goal
completion and zero collisions alone are therefore not evidence of model skill.

On four separate maps, total attempts fell from 4,866 to 3,218. Two routes got
shorter and two got longer. All four completed with both checkpoints. These
maps were excluded from training but inspected during development; the results
are development evaluation, not a fresh blind benchmark.

The three-map recording uses the final GPU trajectories, with accelerated
playback. It is a demonstration of fitted behavior, not unseen-map generalization.
MLX FP32 matches all 40 reference decisions, with a maximum probability
difference of 0.00000681. One movement question averaged 35.1 ms over ten warm
calls on an M2 Max. Through MLX, the three demonstration rollouts reproduce
the published 226 / 131 / 200 attempts exactly (see below). [Download the trained exports](huggingface.md).

[Training result](results/navigation-rehearsal.json) |
[Matched demo comparison](results/navigation-comparison-demo.json) |
[Separate-map comparison](results/navigation-comparison-test.json) |
[ViZDoom gameplay check](results/navigation-doom.json)

### Same model, two questions

The published model was trained on both question types, so it can also be run
the old way. On the same three demonstration maps, with MLX FP32:

| Demonstration seed | Open/blocked attempts (wall hits) | Movement attempts (wall hits) |
| --- | ---: | ---: |
| 2026121201 | 4,084 (1,862) | 226 (0) |
| 2026121202 | 974 (349) | 131 (0) |
| 2026121203 | 741 (289) | 200 (0) |

Both finish all three. The open/blocked run asks up to four questions, one per
side, for each newly observed cell (4,712 / 2,168 / 1,456 questions in all) and
uses the original exploration controller; the movement run asks one question
at each junction (46 / 39 / 72 calls) and uses the DFS controller above. The question and the
controller change together, so this does not isolate either one. The movement
numbers match the published rollouts exactly.
[Results](results/question-comparison.json) |
[Video](../demos/media/question-comparison.mp4), rendered with
`tools/render_question_comparison.py` from maze 1 of the two rollouts. The
rollouts are not committed; rerun the two commands in the results file and
check them against its `rollout_sha256` values.
