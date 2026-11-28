# sixf-3d

sixf-3d is the research codebase for **sixface**, a 2D-to-3D model by Hani ([mhanii](https://github.com/mhanii)). From a single image of an object, sixface generates the six canonical cube-face views and then lifts them into a 3D reconstruction.

**Status: early research, work in progress.** The package layout, configs, and module stubs are in place. Training is still a stub.

## Approach

Training has two stages.

### Stage 1 — six-face diffusion

Fine-tune a lightweight diffusion backbone — Stable Diffusion 1.5, Stable Diffusion 2.1, or Stable Zero123 — to generate the six canonical cube-face views of an object from one input image:

`front`, `back`, `left`, `right`, `top`, `bottom`.

The views share a UNet and are coupled by hybrid cross-view attention:

- **Causal cross-view attention** runs over the six faces in canonical order, so each view can condition on the views that precede it.
- **Epipolar cross-view attention** biases attention between a pair of views toward epipolar correspondences.

Camera geometry enters the network as a **Plücker-ray embedding**. Each pixel carries the Plücker coordinates of the camera ray through that pixel, computed from the view's intrinsics and extrinsics (`src/sixface/models/pluecker.py`).

### Stage 2 — reconstruction head

A 3D reconstruction head is trained on Stage 1's intermediate UNet features. The head turns the multi-view representation into a 3D reconstruction. The module is a stub (`src/sixface/stage2/`).

## Repository layout

```
configs/                  stage1_base.yaml, stage2_base.yaml
data/                     local data (gitignored); see data/README.md
docs/research/            literature notes
scripts/render/           cube-face rendering from 3D assets
src/sixface/              Python package
  models/attention.py     causal and epipolar cross-view attention
  models/pluecker.py      Plücker ray embedding
  stage1/                 six-face diffusion
  stage2/                 reconstruction head
tests/                    import test and Plücker shape test
```

Literature notes live in [`docs/research/`](docs/research/). A literature report will be added there later.

## Install

Requires Python 3.10 or newer.

```bash
pip install -e .
```

Development extras (pytest and ruff):

```bash
pip install -e ".[dev]"
```

## License

MIT. Copyright 2026 Mohamed Hani. See [LICENSE](LICENSE).
