# Published checkpoint configs

The published checkpoint (`bzantium/gemma-3-270m-jev`) was trained with these
configs, each run continuing the previous one. Prepare the data as in the
[training guide](../../docs/training.md), then run, in a single-GPU environment:

```bash
for run in baseline maze-warmup maze-expanded; do
  .venv/bin/python scripts/train.py --config configs/history/$run.json --output runs/$run
done
.venv/bin/python scripts/train.py --config configs/history/navigation.json --output runs/navigation-v1
.venv/bin/python scripts/train.py --config configs/history/navigation-rehearsal.json --output runs/navigation-rehearsal
```

`runs/maze-expanded` is the earlier open/blocked checkpoint referenced by the
MLX, CPU and open/blocked measurements; `runs/navigation-rehearsal` is the
published model. Results are under [docs/results](../../docs/results/).
