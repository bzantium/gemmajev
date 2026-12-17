<h1 align="center">GemmaJev</h1>

<p align="center">Jev-style game decisions with Gemma 3 270M IT and Tunix.</p>

<p align="center">
  <a href="https://huggingface.co/bzantium/gemma-3-270m-jev"><img alt="Hugging Face model" src="https://img.shields.io/badge/Model-Gemma_3_270M-FFD21E?logo=huggingface&amp;logoColor=black"></a>
  <a href="https://huggingface.co/bzantium/gemma-3-270m-jev-mlx"><img alt="MLX model for Apple Silicon" src="https://img.shields.io/badge/Apple_Silicon-MLX-222222?logo=apple&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="Code license: Apache 2.0" src="https://img.shields.io/badge/Code-Apache_2.0-757575"></a>
  <a href="#talk"><img alt="DevFest Surabaya 2026 talk" src="https://img.shields.io/badge/Talk-DevFest_Surabaya_2026-4285F4"></a>
</p>

<p align="center">
  <a href="#demos">Demos</a> |
  <a href="#models">Models</a> |
  <a href="docs/interface.md">Input &amp; output</a> |
  <a href="docs/training.md">Training</a>
</p>

Give the model an observation, a question and possible answers. It scores the
answers in a batch and returns probabilities, without decoding response tokens.
The examples build on [NanoJev](https://github.com/TianyuCodings/NanoJev).

## Talk

<img alt="DevFest" src="docs/assets/devfest-2026.png#gh-light-mode-only" width="320">
<img alt="DevFest" src="docs/assets/devfest-2026-dark.png#gh-dark-mode-only" width="320">

Companion code for **"Building a Jev-style Model with Gemma and Tunix"**, presented at DevFest
Surabaya 2026, hosted by GDG Surabaya in Surabaya, Indonesia, on December 12, 2026. `#DevFest`

No GPU is needed to follow along: play the recorded demos with
`python3 -m http.server 8000 --directory demos`, or run the trained model on CPU with
[Transformers](docs/huggingface.md#transformers). Training needs one Linux GPU and access to the
Gemma 3 270M IT base model on Hugging Face; see the [training guide](docs/training.md).

[Slides](https://docs.google.com/presentation/d/11pkCUXTNRtzHrBkSRiqQaSB58mF-ZP8e_hJV_Pm-llo/edit?usp=sharing) (Google Slides).

This is an independent community project. It is not affiliated with or endorsed by Google or TypeSafe.

## Demos

### ViZDoom: Aim, then fire

[![Jev, NanoJev and GemmaJev aiming and firing in ViZDoom](demos/media/vizdoom.gif)](demos/media/vizdoom.mp4)

The model scores **left, right, shoot and noop** from a text observation.
The three panels replay Jev, NanoJev and our trained Gemma on the same scenario.

### Maze: Find the exit

[![Jev, NanoJev and GemmaJev exploring a 50×50 maze](demos/media/maze.gif)](demos/media/maze.mp4)

Gemma sees a **5×5 local window** and estimates whether each adjacent cell is
open. The shared controller explores and remembers paths; the full map is for
viewers.

### Maze: Navigate with memory

[![Gemma navigating three mazes](demos/media/three-mazes.jpg)](demos/media/three-mazes.mp4)

Gemma chooses a direction at junctions using the local view, goal offset and visit
history. Code handles walls, explored branches and backtracking.
See [how Maze navigation works](docs/navigation.md).

Watch all three recordings locally with just Python:

```bash
python3 -m http.server 8000 --directory demos
```

Open **http://localhost:8000**. No model download or GPU needed for playback.
The two comparison clips come from an earlier checkpoint; the three-maze clip
uses the published model. Videos are accelerated recordings, not live inference.

## Models

Both exports contain the same trained backbone and candidate head in FP32.

| Model | Runtime | Start here |
| --- | --- | --- |
| [gemma-3-270m-jev](https://huggingface.co/bzantium/gemma-3-270m-jev) | Transformers, CPU / CUDA | [Download and run](docs/huggingface.md#transformers) |
| [gemma-3-270m-jev-mlx](https://huggingface.co/bzantium/gemma-3-270m-jev-mlx) | MLX, Apple Silicon | [Run on a Mac](docs/huggingface.md#mlx) |

The weights are public on Hugging Face. These are
candidate-scoring models; use the supplied adapter instead of a chat or text-generation
pipeline. The weights follow the Gemma terms, separately from the code license.

## How it works

```text
State + question + candidate A → Gemma → scalar score A
State + question + candidate B → Gemma → scalar score B
                  ...                       ↓
                                 softmax over candidates
                                            ↓
                                 code builds the response
                                            ↓
                                      game controller
```

Candidates are processed together in a batch on the same model. There is no
autoregressive decoding of a JSON answer: [model.py](gemmajev/model.py) scores
each candidate's final token representation, and
[interface.py](gemmajev/interface.py) pairs probabilities with candidate names.
[train.py](scripts/train.py) trains the backbone and head with Tunix's custom
cross-entropy loss. The controller decides how to turn the response into actions.

```python
import json
from pathlib import Path
from gemmajev.transformers_backend import TransformersGameEngine

engine = TransformersGameEngine("artifacts/gemma-3-270m-jev")
request = json.loads(Path("examples/navigation_request.json").read_text())
response = engine.predict(request)
print(json.dumps(response, indent=2))
```

After [downloading the model](docs/huggingface.md), this executes inference.
See [Maze and Doom requests and recorded responses](docs/interface.md), or the
[Mac setup](docs/mlx.md) for an MLX export.
Trained [Transformers and MLX weights](docs/huggingface.md) are hosted on Hugging
Face; they are not stored in this Git repository.
For GPU serving, use the [vLLM pooling server and game client](docs/vllm.md).

### Relationship to Jev

[Jev](https://docs.typesafe.ai/concepts/system-one) is TypeSafe's System One model
for fast, typed decisions. This project implements a small game-specific
candidate scorer inspired by Jev and NanoJev. It uses supervised training, not
TypeSafe's RLCD, and does not reproduce Jev's proprietary architecture. The
returned probabilities have not been validated as calibrated confidence.

## Train and run

After [setup and data preparation](docs/training.md), one Tunix run trains a
model on Maze movement, Maze open/blocked and ViZDoom questions together:

```bash
.venv/bin/python scripts/train.py --config configs/train.json --output runs/train
```

The [movement recipe](docs/navigation.md) covers the three-maze controller and
the [game guide](docs/demos.md) covers running and recording both interfaces.
Training uses one GPU; checkpoints, data and caches stay inside this repository.

See [gameplay results and measurement details](docs/results.md).

## Code

```text
gemmajev/      Model, question interface, JAX, Transformers and MLX inference
scripts/       Fetch data, prepare inputs, train and evaluate
examples/      Run games or send a single request
demos/         Ready-to-watch recordings, no model required
web/           Templates for replaying your own game traces
tools/         Benchmarks, replay builders and video recording
```

[Development](docs/development.md) | [Training configs](configs)

## Acknowledgments

[Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev),
[NanoJev](https://github.com/TianyuCodings/NanoJev) and
[JevHarness](https://github.com/TianyuCodings/JevHarness) inspired this project.
Built with [Gemma](https://ai.google.dev/gemma),
[Tunix](https://github.com/google/tunix) and [MLX](https://github.com/ml-explore/mlx).

Code: [Apache-2.0](LICENSE). Models, game assets and datasets retain their own
terms; see [NOTICE](NOTICE) and [demo credits](demos/README.md).
