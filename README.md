# VLA-Lite - Minimal Vision-Language-Action (VLA) skeleton

`VLA-Lite` is a small training-ready Vision–Language–Action (VLA) policy skeleton for robotic manipulation.

- **Inputs:** multi-camera images, proprio, language instruction
- **Outputs:** continuous **action chunk** of joint increments (Δq) with **predict horizon** `Ta` and **execute horizon** `Te`
- **Backbone:** `openclip` (pretrained CLIP embeddings) or fully-offline `dummy`
- **Action head:** toy **flow-matching** (ODE / diffusion-style) vector field + sampler
- **Included:** toy dataset + collate, shape sanity checks, tiny training stub

---

## Architecture

**Data flow**

1) **Vision**: per-camera (and per-frame) image embeddings → pooled over time → concatenated over cameras
2) **Language**: instruction string → text embedding
3) **Proprio**: MLP encoder
4) **Fusion**: concatenation → small MLP → conditioning vector `cond`
5) **Action head**: conditional flow-matching head samples an action chunk

**Action chunking**

- Model predicts an action chunk of length `Ta` (flattened internally to `Ta*A`).
- `policy.act(...)` returns only the first `Te` steps (receding-horizon execution).

---

## Tensor conventions

- `B`: batch size
- `Nc`: number of cameras
- `T`: frames per camera (default `T=1`)
- `C,H,W`: image channels / height / width
- `P`: proprio dimension
- `A`: action dimension (DoF per step)
- `Ta`: action prediction horizon (chunk length)
- `Te`: execution horizon (steps to apply before replanning)

Default shapes

- `images`: `(B, Nc, T, 3, H, W)`
- `proprio`: `(B, P)`
- `instruction`: `List[str]` length `B`
- dataset `action`: `(B, Ta, A)`
- training flattens actions internally to `(B, Ta*A)`
- `policy.act(...)` returns: `(B, Te, A)`

Typical

- unimanual: `A=8`
- bimanual: `A=16`
- default: `Ta=16`, `Te=8`

---

## Flow-matching (toy implementation)

We learn a conditional vector field:

`v_θ(x_t, t, cond)`

with a straight-line coupling (rectified-flow style):

- `x0`: ground-truth action chunk (flattened)
- `x1 ~ N(0, I)`: noise endpoint
- `x_t = (1 − t) x0 + t x1`, with `t ~ U[0,1]`

For this coupling, the target field is constant:

- `u_t = x1 − x0`

Training supervises `v_θ(x_t, t, cond)` to match `u_t` via MSE.

Two knobs

- `train_time_samples` (`K`): number of random `t` samples per data item used during training (vectorized over `B*K`).
- `flow_steps`: number of integration steps used at inference to sample from `t=1 → 0` (Euler / Heun / RK4).

---

## Assumptions

- **Action representation:** Δq per step (incremental joint command). This is friendlier to downstream controllers (rate limiting) than directly predicting absolute targets.
- **Images:** already resized to the configured resolution (toy data does this by construction).
- **Backbone preprocessing:** the OpenCLIP preprocess pipeline is intentionally skipped for simplicity; a real dataset adapter should apply the correct normalization/resizing.

---

## Configs

- `configs/unimanual.yaml`
- `configs/bimanual.yaml`

Key fields

- `action_horizon` = `Ta`
- `exec_horizon` = `Te`
- `flow_steps`: inference sampler steps
- `train_time_samples`: number of `t` samples per batch item for training supervision
- `action_representation`: semantic tag for downstream control integration (currently `delta_q`)

---

## Quickstart (Docker)

### Prerequisites

- Docker (20.10+)
- NVIDIA driver + **NVIDIA Container Toolkit** (required for `--gpus all`)

### Build

From the repo root:

```bash
cd docker
bash build.sh
```

### Run (interactive dev)

`docker/run.sh` bind-mounts the repo into the container so edits persist locally.

```bash
cd docker
bash run.sh
```

### Inside the container (first time)

```bash
uv venv .venv
source .venv/bin/activate
uv sync
uv pip install -e .
```

### Shape sanity checks

Offline / no downloads:

```bash
uv run python scripts/sanity_check_shapes.py --config configs/unimanual.yaml --backbone dummy
uv run python scripts/sanity_check_shapes.py --config configs/bimanual.yaml  --backbone dummy
```

OpenCLIP (downloads weights on first run):

```bash
uv run python scripts/sanity_check_shapes.py --config configs/unimanual.yaml --backbone openclip
uv run python scripts/sanity_check_shapes.py --config configs/bimanual.yaml  --backbone openclip
```

### Toy training

```bash
uv run python scripts/train_toy.py --config configs/unimanual.yaml --backbone dummy   --epochs 5
uv run python scripts/train_toy.py --config configs/bimanual.yaml  --backbone dummy   --epochs 5
```

(Optional OpenCLIP)

```bash
uv run python scripts/train_toy.py --config configs/unimanual.yaml --backbone openclip --epochs 5
```

---

## Quickstart (Local)

```bash
uv venv .venv
source .venv/bin/activate
uv sync
uv pip install -e .

uv run python scripts/sanity_check_shapes.py --config configs/unimanual.yaml --backbone dummy
uv run python scripts/train_toy.py          --config configs/unimanual.yaml --backbone dummy --epochs 5
```

---

## Extending to real robot teleop data

1) **Dataset adapter**
   - Implement a dataset that yields `{images, proprio, instruction, action}`
   - Target shapes: `images: (Nc,T,3,H,W)`, `action: (Ta,A)`
   - Apply **OpenCLIP normalization/resizing** (and any camera-specific undistortion/cropping) in the adapter.

2) **Temporal context (`T>1`)**
   - **Frame stack + pooling** (cheap baseline): encode each frame, then pool over time (mean/max) per camera.
   - **Temporal attention/encoder** (stronger): run a small Transformer/GRU over per-frame embeddings per camera, then pool.
   - **3D vision encoder** (heavier): replace the image backbone with a video backbone (e.g., TimeSformer-style) if needed.

3) **Controller wrapper + safety**
   - Δq clamp (rate limits / per-joint step bounds)
   - compute `q_des = q + Δq` and clamp to joint limits
   - optional smoothing / filtering

4) **Deployment I/O**
   - camera drivers, robot state subscriptions, realtime loop, and a receding-horizon execution policy.

---

## Attribution

- [OpenCLIP](https://github.com/mlfoundations/open_clip): pretrained CLIP backbones via the `open_clip_torch` package
