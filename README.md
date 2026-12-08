# GammaOCSR

Standalone inference package for **ODAN-OCSR Gamma v1.1** — a compact (`~54M` parameters) vision-autoregressive OCSR model covering organic molecules, stereochemistry, organometallic coordination complexes (dative bonds, η-ligands, counterions), superatom abbreviations, and Markush structures.

## Key Features

- **Native `bf16` + fused SwiGLU + `channels_last` ConvNeXt-Small FPN encoder** (`448×576` isotropic padding, chunked streaming `cross-KV` into a shared static workspace to keep peak VRAM low).
- **Shared-pool CUDA Graphs (`use_cuda_graph=True`)**: pure PyTorch (zero `g++` / Triton / TensorRT dependencies), ONE shared `graph_pool_handle()` + static `cap=128` workspace across greedy/beam buckets with seamless eager fallback for sequences `> 128` tokens.
- **Auto-routing (`<ord:spatial>` / `<ord:canon>`)** via built-in `ChemGraphHead` (98-element presence + 16 multiplicity/topology channels + 3-class `IonChargeHead`).
- **Adaptive beam search (`greedy -> beam-8`)** with shared un-repeated cross-KV, active-batch compaction, tail-patience early stopping (`early_stop_k=6`, `early_stop_patience=24` kills looping straggler beams without truncating genuine longer hypotheses), and optional grammar-constrained fallback.
- **Full Gamma v1.1 reranker**: Marginal MAP + `ChemGraphHead` + `IonChargeHead` + Tier-1/Tier-2 chemical plausibility (`csd_ml_reference.json`) + 2D `<r>` ring grounding + `metal-coord-canon-v4` (`canon_v3`).
- **2D atom graph via `CoordConfHead`**: reuses greedy `(xy, conf)` traces directly for non-escalated crops (~80-85% of inputs) and runs one `< 1 ms` teacher-forced pass only for escalated crops.
- **Two-stage CPU/GPU split API**: `preprocess_image()` → `predict_prepared_gpu()` → `postprocess_item()` (overlapped automatically in multi-batch `predict_images()` and directly callable from thread-pool workers).
- **Celery remote interface (`gamma_ocsr.remote`)**: wire-compatible with `molscribe.remote` / `rxnscribe.molscribe_client.CeleryMolScribe`.

## Installation

```bash
pip install .
```

## Quick Usage

```python
from gamma_ocsr import GammaOCSR

model = GammaOCSR(
    "odan_ocsr_gamma_v1_1_best.pt",
    device="cuda",
    dtype="bf16",
    mode="adaptive",
    beam_size=8,
    early_stopping=True,
)

preds = model.predict_images(
    ["crop1.png", "crop2.png"],
    batch_size=32,
    return_atoms_bonds=True,
    return_confidence=True,
)
print(preds[0]["smiles"], preds[0]["confidence"], len(preds[0]["atoms"]))
```
