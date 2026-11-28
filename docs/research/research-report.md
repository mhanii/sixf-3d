# 6-Face Next-View Pre-Training for 2D-to-3D

Live Page: [6-Face Next-View Pre-Training for 2D-to-3D: Research Report](https://cursor.com/canvas/store-2887512b-6c95-4233-ac97-35587e2223ed/2716c03d-1c91-4328-8b58-9ae2262f97ef)

Hani, this report checks your two-stage idea against the real literature: which model to fine-tune, which data, what is already published, and where a paper can still be novel.

## Contents

- [Executive summary](#executive-summary)
- [Recommended plan](#recommended-plan)
- [Candidate base models](#candidate-base-models)
- [Closest prior work](#closest-prior-work)
- [Novelty verdict](#novelty-verdict)
- [Sharpened paper angles](#sharpened-paper-angles)
- [Datasets and rendering](#datasets-and-rendering)
- [Evaluation protocol](#evaluation-protocol)
- [Implementation building blocks](#implementation-building-blocks)
- [Compute plan and cost](#compute-plan-and-cost)
- [Risks and open questions](#risks-and-open-questions)
- [Sources](#sources)

## Executive summary

> **Most important finding.** The individual pieces are already published: 6 orthographic cube faces with top and bottom (CRM, ECCV 2024), cube faces with epipolar attention reduced to row/column attention (Direct and Explicit 3D Generation, 3DV 2025), next-view prediction for single-image-to-3D (AR-1-to-3, ICCV 2025), causal masks with per-view noise (CausNVS, 2025), and reconstruction from diffusion latents instead of RGB (Turbo3D, Wonderland). A paper that only combines them will read as incremental.

- What still looks open: a controlled study showing that next-view multi-view diffusion pre-training is a 3D representation learner, measured by how little 3D ground truth Stage 2 needs (data-efficiency curves). That is the part that earns the LLM pre-training analogy.
- Also open: using intermediate UNet features at a chosen timestep, not RGB or $$x_0$$ latents, reshaped straight into a triplane. Orthographic cube faces line up pixel-for-pixel with triplane planes, as CRM showed for RGB.
- A detail that changes the design: a causal mask in a single parallel pass does not by itself give later views fewer degrees of freedom. All views are denoised at the same noise level. You need per-view noise levels (diffusion forcing, as in CausNVS) or a staggered schedule.
- Recommended start: initialise from CRM's 6-view pixel-diffusion UNet (MIT license, SD 2.1-base lineage, 256 px, true cube layout). Train on an Objaverse LVIS or Objaverse++ quality subset rendered to 6 orthographic faces. Evaluate on the GSO-30 split plus OmniObject3D.
- Budget honestly: about 2–3 weeks of a single A100 (est. $500–1,500) for a credible Stage 1 + Stage 2 at 256 px. The earlier chat estimate of 24–48 h for Stage 1 was optimistic.

## Recommended plan

```mermaid
flowchart LR
  in["Input image<br/>front face, 256 px"]
  s1["Stage 1: cube-face diffusion<br/>CRM/ImageDream UNet + Plücker + epipolar row/col + block-causal mask, per-view noise"]
  views["6 faces<br/>F, L, R, T, B, Back"]
  feat["Mid/up-block features<br/>chosen timestep t*"]
  tri["Rolled-out triplane<br/>faces map to planes directly"]
  s2["Stage 2 head<br/>SDF/Flexicubes or 3DGS"]
  in --> s1
  s1 -->|"pretext output"| views
  s1 -->|"tap"| feat
  feat --> tri
  tri --> s2
```

1. **Base model: CRM pixel-diffusion UNet.** Already generates front, right, back, left, up and down orthographic views at 256 px from one image. MIT license. Ablate init from SD 2.1-base and Stable Zero123 to show what the prior contributes.
2. **Data: Objaverse LVIS (46K) or an Objaverse++ high-quality subset.** Render 6 orthographic faces plus depth, normals and 16–24 random perspective views per object for Stage-2 supervision. Hold out GSO and OmniObject3D entirely.
3. **Stage 1 objective: next-view denoising.** Block-causal order $$F \rightarrow \{L,R\} \rightarrow \{T,B\} \rightarrow \text{Back}$$, per-view independent noise levels, epipolar row/column mask plus a few global summary tokens. Train with random "given" subsets so any face can be the context.
4. **Stage 2: frozen-or-LoRA backbone + triplane head.** Tap mid-block and first up-block features at a fixed $$t^*$$, reshape the cube faces into a rolled-out triplane (CRM-style), and decode an SDF or Gaussians.
5. **Headline experiment: data-efficiency curves.** Train Stage 2 with 1%, 5%, 25%, 100% of 3D ground truth. Compare features from your model against DINOv2, SD 2.1, Zero123++, CRM and a non-causal twin.
6. **Baselines.** Zero123++ v1.2 + InstantMesh, CRM, Era3D, Wonder3D, AR-1-to-3, LGM, SyncDreamer, plus TripoSR/SF3D as feed-forward references.

## Candidate base models

### Specs

| Model | Backbone / size | Views and layout | Resolution | Compute note |
| --- | --- | --- | --- | --- |
| CRM pixel-diffusion (thu-ml) | ImageDream init (SD 2.1-base lineage), UNet ~0.9B | 6 orthographic: 4 ring views + up + down (true cube) | 256 | Reports ~10 s full pipeline on an A800; low-memory inference listed as TODO |
| Zero123++ v1.1 / v1.2 | SD 2 v-prediction UNet ~0.9B | 6 views tiled 3x2; azimuth 30–330 step 60; elev 30/-20 (v1.1), 20/-10 (v1.2) | 320 per view (960x640 grid) | ~5 GB inference (README) |
| Stable Zero123 / Zero123C | sd-image-variations (SD 1.x lineage) ~0.9B | 1 view per pass, relative camera pose | 256 | Trained on one 8xA100-80GB node |
| SD 1.5 / SD 2.1 | UNet ~860M / ~865M | Single image, text-conditioned | 512 / 768 | Blank slate: no 3D prior |
| SD-Turbo | SD 2.1 distilled with ADD | Single image, 1–4 steps | 512 | Good for later distillation, poor to fine-tune multi-view |
| MVDream | SD 2.1-base or SD 1.5 | 4 ring views, 90 deg apart, text-conditioned | 4x256 | Light |
| ImageDream | SD 2.1-base | 4 ring views, image-prompted | 4x256 | Light |
| Wonder3D | SD Image Variations (SD 1.x lineage) | 6 ortho views az 0, 45, 90, 180, -90, -45 at elev 0 in input frame; RGB + normals | 256 | Trained 3 days on 8xA800 |
| Era3D | SD 2.1-unclip | 6 views (Wonder3D layout), row-wise attention, elevation + focal regression | 512 | Trained ~30 h on 16xH800 |
| SyncDreamer | Zero123 init | 16 views at elev 30, 3D volume attention | 256 | Tested on 40 GB A100; <10 GB possible |
| MV-Adapter | Adapter on SD 2.1 or SDXL | 6 ortho views az 0, 45, 90, 180, 270, 315 | 512 (SD2.1) / 768 (SDXL) | SD2.1 geometry adapters <10 GB; trained on 8xA100 |
| Hunyuan3D-1 (multiview) | Lite: SD 2.1; Standard: SDXL | 6 views az 0–300 step 60 at elev 0, 3x2 grid | 960x640 grid (Lite) | Standard ~3x Lite params |
| Hunyuan3D-2 | Shape DiT + multiview paint model | Shape-first; multiview used for texture | - | Heavy |
| SV3D | Stable Video Diffusion ~1.5B | 21-frame orbit | 576 | Trained ~6 days on 32xA100-80GB |
| SV4D / SV4D 2.0 | SVD-based, dynamic | Multi-frame x multi-view (4D) | 576 | Not relevant for static objects |
| Stable Virtual Camera (SEVA) | 1.3B, SD 2.1 VAE + UNet expanded | Any number of input/target views; Plücker rays | 576 | Heavy for 1 GPU |
| AR-1-to-3 | Zero123++ grid, autoregressive rows | 6 views, near to far, next-view prediction | 320 per view | Weights on HF |
| CAT3D | Multi-view LDM with camera raymaps | Any views | - | Weights not released |

### License and fit

| Model | License | Commercial | Fit for 6-face + causal | Role |
| --- | --- | --- | --- | --- |
| CRM pixel-diffusion (thu-ml) | MIT (code + HF weights) | Yes | Highest: exact cube layout incl. top/bottom; best init | Recommended init |
| Zero123++ v1.1 / v1.2 | Code Apache-2.0; weights CC-BY-NC 4.0 | No | Medium: grid tiling, no top/bottom, fixed elevations | Must-beat baseline (with InstantMesh) |
| Stable Zero123 / Zero123C | SAI Non-Commercial Research Community; Zero123C: SAI Community License | C only | Low-medium: no cross-view attention | Init ablation |
| SD 1.5 / SD 2.1 | CreativeML OpenRAIL-M / OpenRAIL++ | Yes | Low: everything must be learned | Init ablation (from scratch) |
| SD-Turbo | Stability license (see [stability.ai/license](https://stability.ai/license)) | Via license | Low | Skip for Stage 1 |
| MVDream | OpenRAIL | Yes | Medium: 4 ring views, text-only | Related work |
| ImageDream | Code Apache-2.0; weights OpenRAIL | Yes | High: CRM extended it to 6 cube views | Alt init |
| Wonder3D | Code MIT (GitHub); HF weights tagged AGPL-3.0 | AGPL | High (ortho, input-view frame), no top/bottom | Baseline |
| Era3D | Code AGPL-3.0 (HF card says Apache-2.0) | AGPL | High for row-wise epipolar idea; no top/bottom | Baseline + code to fork |
| SyncDreamer | MIT | Yes | Low-medium | Baseline (defines GSO-30) |
| MV-Adapter | Apache-2.0 | Yes | High: clean adapter design, ortho renders released | Code pattern to copy |
| Hunyuan3D-1 (multiview) | Tencent Hunyuan Non-Commercial License | No | Medium | Optional baseline |
| Hunyuan3D-2 | Hunyuan 3D 2.0 Community License: does not apply in EU, UK, South Korea | Not in EU | Low | Avoid (you are in Spain) |
| SV3D | Stability license (HF tag sv3d-nc-community) | Check | Low: heavy, orbit only | NVS baseline |
| SV4D / SV4D 2.0 | Stability AI Community License | Via license | Not relevant | Skip |
| Stable Virtual Camera (SEVA) | Stability AI Non-Commercial | No | Medium: Plücker + variable views reference | Read the code |
| AR-1-to-3 | Code BSD-3-Clause; weights on HF | Check | Direct competitor (next-view) | Must-beat baseline |
| CAT3D | Not released | - | - | Cite only |

UNet sizes for the SD lineage are the standard SD 1.x/2.x figures. Compute notes are as reported in each paper or README. No open model except CRM's diffusion and the 3DV 2025 paper (no code found) outputs true top and bottom faces. Every other 6-view model uses a ring of elevation-0 or near-0 views.

Hunyuan3D 2.0's license states it does not apply in the European Union, the UK or South Korea. Since you are in Spain, treat it as unavailable. Zero123++ weights are CC-BY-NC, which is fine for a paper but not for a product.

## Closest prior work

### Cube faces + epipolar

| Work | What it does | Overlap with your idea |
| --- | --- | --- |
| CRM (ECCV 2024) | 6 orthographic views incl. up/down from ImageDream; conv UNet maps them straight to a rolled-out triplane | Already does your cube faces and your Stage-2 triplane idea (from RGB + coordinate maps) |
| Direct and Explicit 3D Gen. (3DV 2025, arXiv 2411.10947) | 6 ortho views front/back/left/right/top/bottom; epipolar attention reduced to row/column attention; depth + Gaussian features | Already does cube faces + ray-pinned row/column attention. No code found. |
| Era3D (NeurIPS 2024) | Row-wise attention from epipolar geometry on 6 elev-0 views; regresses elevation and focal | Already does the "orthogonal views collapse epipolar lines to rows" trick |
| EpiDiff (CVPR 2024) | Lightweight localized epipolar attention block inserted into a frozen diffusion model, 16 views | Epipolar block as an add-on: done |
| SPAD (CVPR 2024) | 3D self-attention across views + epipolar mask + Plücker embeddings | Epipolar mask + Plücker together: done |
| MVDiffusion (NeurIPS 2023) | Correspondence-aware attention for panoramas | Pixel-correspondence attention: done |
| CubeDiff (ICLR 2025) | 6 cubemap faces denoised jointly with cross-face attention (panoramas, inside-out) | Cube-face joint generation: done (for scenes) |
| ConsisSyn (arXiv 2502.18219) | Training-free epipolar attention to input + previously generated views, autoregressive | Epipolar + autoregressive: done (training-free) |
| GeNVS (2023) | 3D feature volume + diffusion, autoregressive NVS | Early 3D-aware AR NVS |

### Causal / next-view

| Work | What it does | Overlap with your idea |
| --- | --- | --- |
| AR-1-to-3 (ICCV 2025) | Next-view prediction on the Zero123++ grid: near views first, far views conditioned via Stacked-LE + LSTM-GE | Closest to your "fewer degrees of freedom later" idea, for single-image-to-3D |
| CausNVS (arXiv 2509.06579, Google) | Causal mask across views + per-frame independent noise (diffusion forcing) + CaPE + KV cache | Causal mask in a UNet with per-view noise: done (scenes, not cube faces) |
| MV-AR (ICCV 2025) | Token-level autoregressive multi-view generation; "Shuffle View" augmentation | Next-view AR (LLM-style tokens): done |
| NAMVIS (arXiv 2610.04722, Oct 2026) | Next-scale AR multi-view synthesis with projective pose encoding | Very recent; shows the AR-for-views space is crowded |
| SV3D, Hi3D, VideoMV | Video diffusion as orbit generator | Sequential views via video priors |

### Features as 3D backbone

| Work | What it does | Overlap with your idea |
| --- | --- | --- |
| Turbo3D (CVPR 2025) | Latent GS-LRM consumes 4 multi-view latents directly, no VAE decode; same quality, ~22% faster | Reconstruction from latents (not RGB): done |
| Wonderland (CVPR 2025) | 3DGS reconstruction model built on video-diffusion latent space | "First" latent-space LRM claim: done |
| Cycle3D (2024) | Feeds per-step $$x_0$$ latent estimates into a recon model inside the denoising loop | Latent recon in the loop: done |
| DMV3D (ICLR 2024) | The denoiser itself is a triplane LRM | Joint denoise + reconstruct |
| TRELLIS (2024, MIT) | DINOv2 multi-view features aggregated into sparse voxels as structured 3D latents | Feature unprojection into a voxel grid: done (with DINOv2) |
| FLUX3D (arXiv 2606.24874, 2026) | Swaps DINOv2 for FLUX diffusion features in TRELLIS-style voxels; decoder-only to 3DGS | Diffusion features as the 3D latent: done (image model, not multi-view) |
| DiffuView (CVPR 2026) | Multi-view diffusion pre-training, then UNet up-block features used as a 3D-aware backbone (robotics) | Your "pre-train then reuse features" analogy: done, but for robot policies, not 3D reconstruction |
| LGM, InstantMesh, CRM, LRM, GRM, MeshLRM | Feed-forward reconstruction from generated RGB views | The RGB-bottleneck baselines you would beat |

Scaling and data-efficiency context: LVSM (2024) shows a view-synthesis transformer with minimal 3D inductive bias can beat geometry-heavy designs at scale. VFusion3D and LRM-Zero study where 3D training data comes from, and Objaverse++ argues that a smaller, cleaner dataset trains better. None of them measures how multi-view diffusion pre-training cuts the 3D labels a reconstruction head needs.

## Novelty verdict

| Component | Status | Evidence |
| --- | --- | --- |
| 6 cube faces incl. top/bottom | Done | CRM; Direct and Explicit 3D Gen. |
| Epipolar / ray-pinned attention as row-column attention | Done | Era3D; 2411.10947; EpiDiff; SPAD |
| Plücker ray conditioning | Standard | SPAD; SEVA; CAT3D (raymaps) |
| Global reference / summary tokens | Standard | Zero123++ reference attention; ImageDream global + local conditioning |
| Next-view (near to far) generation for image-to-3D | Done | AR-1-to-3; MV-AR; CausNVS |
| Block-causal + epipolar mask in one pass, per-view noise, on cube faces | Not found | Plausible contribution, but reviewers will call it a combination |
| Recon from diffusion latents instead of RGB | Done | Turbo3D; Wonderland; Cycle3D |
| Intermediate UNet features at $$t^*$$ reshaped into a triplane | Not found | Closest: FLUX3D (image features to voxels), DiffuView (robotics) |
| Pre-training cuts the 3D labels Stage 2 needs (data-efficiency law) | Not found | Strongest angle; makes the LLM analogy testable |
| Which causal order is best (learned vs fixed) | Not found | Good ablation axis |

"Not found" means our searches of arXiv, CVF, GitHub and Hugging Face turned up no paper that does it. It does not prove nobody has. Run a final arXiv sweep before submitting, since this area moves monthly.

## Sharpened paper angles

1. **A. "Next-view pre-training is a 3D representation learner."** Claim: features from a cube-face, next-view diffusion model reach a given Chamfer / F-score with 5–10x fewer 3D-labelled objects than DINOv2, SD 2.1 or non-causal multi-view features. Deliverable: label-efficiency curves and a pre-training-compute vs downstream-quality plot (your "scaling law").
    - Must beat: CRM and InstantMesh trained on the same label budget; DINOv2 + triplane head (TRELLIS-style); Zero123++ features.
2. **B. "Features, not pixels: cube faces are a triplane."** Claim: tapping UNet features at a tuned timestep and reshaping cube faces directly into a rolled-out triplane beats RGB (CRM), $$x_0$$ latents (Turbo3D/Cycle3D-style) and VAE latents, at lower cost. Deliverable: a timestep x layer sweep, like diffusion-feature probing papers.
    - Must beat: CRM, InstantMesh, LGM, Direct and Explicit 3D Gen. numbers on GSO.
3. **C. "Ordered degrees of freedom."** Claim: block-causal ordering with per-view noise (diffusion forcing) cuts back-face drift versus joint generation and versus AR-1-to-3's sequential passes, at single-pass cost. Deliverable: per-face error vs order index, order ablations, MEt3R consistency.
    - Must beat: Era3D, Wonder3D, CRM diffusion (joint), AR-1-to-3 (sequential), CausNVS-style causal without epipolar.

> **Suggested framing.** Lead with A and B as the paper, and use C as the architecture section and ablation. A alone is a strong workshop or main-track story. A plus B gives two clear, testable claims.

## Datasets and rendering

| Dataset | Size | Type | License | Fit |
| --- | --- | --- | --- | --- |
| Objaverse 1.0 | 800K+ objects | Synthetic meshes | ODC-By (collection); per object CC: 721K CC-BY, 25K NC, 52K NC-SA, 16K SA | Main training source |
| Objaverse LVIS subset | 46,207 objects, 1,156 categories | Curated subset | As Objaverse | Used by Wonder3D and 2411.10947; good 1-GPU size |
| Objaverse++ | Quality scores for Objaverse (10K manual labels + classifier) | Annotations | ODC-By | Filter for clean, textured objects |
| Objaverse-XL | 10M+ objects | Mixed sources, noisy | ODC-By (collection); per-object licenses vary | Only for scaling runs |
| G-Objaverse (gobjaverse) | 280K objects x 38 views, 512 px, incl. top/bottom | Pre-rendered RGB, albedo, depth, normal | HF card MIT (object licenses still apply) | Pre-rendered supervision views |
| MV-Adapter Ortho10View / Rand6View | High-quality Objaverse subset, 1024 px | Pre-rendered ortho RGB, depth, normal | MIT (gated) | Ready-made ortho ring views |
| Google Scanned Objects | 1,030 scanned items | Real scans | CC-BY 4.0 | Evaluation (GSO-30) |
| OmniObject3D | 6,000 scans, 190 categories | Real scans | CC BY 4.0 | Out-of-domain evaluation |
| ABO | 7,953 3D models | Product meshes | CC BY 4.0 (changed from NC in 2023) | Extra eval or training |
| Toys4K | 4,000 objects (4,179 in paper), 105 categories | Meshes | Request access | Extra eval |
| MVImgNet | Large real multi-view video set | Real captures, no meshes | CC BY-NC 4.0 | Real-image robustness |
| CO3D v2 | Real object videos, 50 categories | Real captures | CC BY-NC 4.0 | Real-image robustness |
| ShapeNet | Core: 55 categories | Synthetic, category-level | Research terms of use | Legacy baselines only |
| 3D-FUTURE | 16,563 furniture instances | Synthetic | Non-commercial (CC BY-NC 4.0) | Optional |

- No public dataset ships ready-made cube faces with top and bottom at your camera convention, so plan to render your own. Use G-Objaverse or MV-Adapter renders to cross-check or for Stage-2 views.
- Rendering code to fork: Wonder3D `render_codes` (orthographic, input-view frame), [allenai/objaverse-rendering](https://github.com/allenai/objaverse-rendering) (Zero123's Blender script), SyncDreamer's Blender script, and [huanngzh/bpy-renderer](https://github.com/huanngzh/bpy-renderer) (MV-Adapter author).
- Render per object: 6 orthographic faces (RGB, depth, normal, alpha) at 256 px. Add 16–24 random perspective views for Stage-2 losses, and 2–3 inputs at random elevation if you want robustness to non-frontal photos.
- Licensing: filter out CC-BY-NC objects if you might want a commercial-clean model later. That is what Stability did for Stable Zero123C.

## Evaluation protocol

| What | Metric | Standard setup |
| --- | --- | --- |
| Novel views | PSNR, SSIM, LPIPS | GSO-30 split from SyncDreamer (256 px, input 000.png, 16 views); also report on your 6 faces |
| Geometry | Chamfer distance, Volume IoU, F-score at a threshold | GSO-30 + OmniObject3D; align scale and pose before scoring; CRM and 2411.10947 also report depth error |
| Texture of meshes | PSNR / SSIM / LPIPS / CLIP-sim on renders | e.g. 24 renders at elev 0/15/30 as in CRM |
| Multi-view consistency | MEt3R (CVPR 2025), reprojection error with GT depth | Report per face and per causal order index |
| Pre-training value (angle A) | Chamfer / F-score vs % of 3D labels | Same Stage-2 head for every backbone; 3 seeds |

For reference, SyncDreamer reports PSNR 20.05, SSIM 0.798, LPIPS 0.146, Chamfer 0.0261 and Volume IoU 0.5421 on GSO-30. 2411.10947 reports Chamfer 0.0135 and Volume IoU 0.7339 on GSO. Its split may differ, so check before comparing.

## Implementation building blocks

| | |
| --- | --- |
| **Fork for Stage 1** | [thu-ml/CRM](https://github.com/thu-ml/CRM) (MIT) for the cube-face UNet; [pengHTYX/Era3D](https://github.com/pengHTYX/Era3D) (AGPL-3.0) for row-wise attention; [huanngzh/MV-Adapter](https://github.com/huanngzh/MV-Adapter) (Apache-2.0) for clean attention-processor code |
| **Fork for Stage 2** | thu-ml/CRM triplane UNet + Flexicubes; [TencentARC/InstantMesh](https://github.com/TencentARC/InstantMesh) (Apache-2.0); [3DTopia/OpenLRM](https://github.com/3DTopia/OpenLRM) (Apache-2.0); [microsoft/TRELLIS](https://github.com/microsoft/TRELLIS) for voxel features (MIT) |
| **Causal reference** | [HVision-NKU/AR123](https://github.com/HVision-NKU/AR123) (BSD-3); CausNVS paper for diffusion-forcing details (no code found) |
| **Pipelines** | diffusers custom pipelines (`sudo-ai/zero123plus-pipeline`, MV-Adapter pipelines) as templates for a 6-view pipeline |
| **Sparse attention** | PyTorch FlexAttention: write `mask_mod(b, h, q_idx, kv_idx)` and `create_block_mask` once; fully masked 128x128 blocks are skipped. Examples in [meta-pytorch/attention-gym](https://github.com/meta-pytorch/attention-gym) (BSD-3) |
| **Consistency metric** | MEt3R ([arXiv 2501.06336](https://arxiv.org/abs/2501.06336)) |

A Plücker ray is direction $$d$$ plus moment $$o \times d$$:

$$
r = (d,\, o \times d)
$$

For orthographic cube cameras $$d$$ is constant per face and the origin $$o$$ slides across the image plane, so the 6-channel map still encodes every pixel's ray uniquely. Zero-init the extra input-conv channels.

```python
# Hybrid block-causal + epipolar mask for 6 cube faces with FlexAttention (PyTorch >= 2.5)
import torch
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

H = W = 32                      # latent side at 256 px (SD VAE /8); repeat per UNet level
N = H * W                       # tokens per face
LEVEL = torch.tensor([0, 1, 1, 2, 2, 3])   # F, L, R, T, B, Back  -> causal tiers
G = 8                           # global summary tokens appended at the end

def build_epipolar(eps=1):
    """allowed[q, k] for q,k in [0, 6N): True if k lies within eps px of q's ray
    projected into k's face. Compute with your camera convention: cast the ortho ray
    of q, sample points along it, project into each face. For orthogonal cube faces
    this reduces to shared-row / shared-column bands (Era3D, 2411.10947)."""
    allowed = torch.zeros(6 * N, 6 * N, dtype=torch.bool)
    # ... fill from geometry; same-face pairs = True (keeps intra-view self-attention)
    return allowed

EPI = build_epipolar().cuda()
LV = LEVEL.repeat_interleave(N).cuda()
T = 6 * N

def mask_mod(b, h, q, k):
    q_glob, k_glob = q >= T, k >= T
    qi, ki = q.clamp(max=T - 1), k.clamp(max=T - 1)
    causal = LV[ki] <= LV[qi]                 # earlier or same tier only
    geo = EPI[qi, ki]
    view_tok = (~q_glob) & (~k_glob) & causal & geo
    to_glob = (~q_glob) & k_glob              # every token reads summary tokens
    glob_rd = q_glob                          # summary tokens read everything
    return view_tok | to_glob | glob_rd

block_mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=T + G, KV_LEN=T + G)
# out = flex_attention(q, k, v, block_mask=block_mask)
# NOTE: summary tokens that read all faces leak 'future' faces to earlier ones.
# For strict causality, use one summary group per tier, readable only by later tiers.
# Pair this with per-face noise levels t_i (diffusion forcing) so earlier tiers are cleaner.
```

## Compute plan and cost

| Phase | 1x A100 80GB (est.) | 1x RTX 4090 24GB (est.) | Notes |
| --- | --- | --- | --- |
| Rendering 46K objects (6 faces + ~20 views, 256 px) | 1–3 days on the GPU box or many CPU cores | Same | Blender Eevee is faster; Cycles cleaner |
| Stage 1 fine-tune (attention + LoRA, bf16, grad checkpointing) | 5–10 days (120–240 GPU-h) | 2–3x longer, batch 2–4 | From CRM/ImageDream weights; 20–40K steps |
| Stage 2 triplane head | 3–7 days | Tight at 24 GB; lower triplane res | CRM's full recon model took 8xA800 x 6 days |
| Data-efficiency sweep (4 label budgets x 3 seeds, small heads) | 3–5 days | Slow | Can share a frozen backbone and cached features |
| Total | About 2–3.5 weeks; est. $500–1,500 | About 5–8 weeks | A100 rental listed around $1.2–2.2/h (RunPod pricing page, Nov 2026) |

Reference points from the papers: Wonder3D took 3 days on 8xA800 at 256 px (about 576 GPU-h), Era3D about 30 h on 16xH800 at 512 px (about 480 GPU-h), and SV3D about 6 days on 32xA100. Starting from a model that already makes cube views, at 256 px with frozen convolutions, is what makes a single GPU realistic. All single-GPU figures above are our estimates.

## Risks and open questions

### Risks

- Error cascading: a bad side view locks the back view (AR-1-to-3, CausNVS both show drift).
- Causal mask without per-view noise gives no real degrees-of-freedom ordering.
- Lighting: baked shadows break epipolar color matching across faces.
- Orthographic outputs vs perspective photos: real inputs show focal distortion.
- Input elevation: a 30-degree photo is not a clean "front" face, so top and bottom faces become ambiguous.
- Hard epipolar masks may stop helping at scale (LVSM).
- Six faces miss concavities and self-occlusion (noted in the Wonder3D README).

### Mitigations that exist

- Train with noise augmentation on context faces and with self-generated contexts (CausNVS, diffusion forcing).
- Per-view noise levels, or a staggered "pyramid" schedule where earlier tiers finish first.
- Random HDRI lighting in renders (Zero123++), global summary tokens, optional albedo target.
- Era3D's elevation + focal regression, or Zero123++ v1.2's fixed 30-degree FOV output convention.
- Define faces in the input-camera frame (Wonder3D) and add an elevation head (Era3D).
- Frame the mask as a label- and compute-efficiency win and show the crossover, not as "more accurate".
- Keep Stage-2 supervision from 16–24 random views, not only the 6 faces.

- Open question: does causal ordering help representation quality (angle A) even if it does not help image quality? This is worth testing early with a cheap probe.
- Open question: which timestep and layer give the best 3D features? Expect a mid-noise sweet spot, as in diffusion-feature probing work. Sweep it rather than guess.
- Licensing check before any release: Zero123++, Stable Zero123, SEVA and Hunyuan3D-1 are non-commercial; Era3D and Wonder3D weights are AGPL; Hunyuan3D-2 is excluded in the EU.

## Sources

1. [CRM: Single Image to 3D Textured Mesh with Convolutional Reconstruction Model](https://arxiv.org/abs/2403.05034) — arXiv 2403.05034
2. [Direct and Explicit 3D Generation from a Single Image (3DV 2025)](https://arxiv.org/abs/2411.10947) — arXiv 2411.10947
3. [AR-1-to-3: Single Image to Consistent 3D Object via Next-View Prediction (ICCV 2025)](https://arxiv.org/abs/2503.12929) — arXiv 2503.12929
4. [CausNVS: Autoregressive Multi-view Diffusion](https://arxiv.org/abs/2509.06579) — arXiv 2509.06579
5. [MV-AR: Auto-Regressively Generating Multi-View Consistent Images (ICCV 2025)](https://arxiv.org/abs/2506.18527) — arXiv 2506.18527
6. [NAMVIS: Next-Scale Autoregressive Multi-View Image Synthesis](https://arxiv.org/abs/2610.04722) — arXiv 2610.04722
7. [Era3D: Efficient Row-wise Attention (NeurIPS 2024)](https://arxiv.org/abs/2405.11616) — arXiv 2405.11616
8. [EpiDiff (CVPR 2024)](https://arxiv.org/abs/2312.06725) — arXiv 2312.06725
9. [SPAD: Spatially Aware Multiview Diffusers](https://arxiv.org/abs/2402.05235) — arXiv 2402.05235
10. [MVDiffusion (NeurIPS 2023)](https://arxiv.org/abs/2307.01097) — arXiv 2307.01097
11. [GeNVS: Generative Novel View Synthesis with 3D-Aware Diffusion](https://arxiv.org/abs/2304.02602) — arXiv 2304.02602
12. [CubeDiff (ICLR 2025)](https://arxiv.org/abs/2501.17162) — arXiv 2501.17162
13. [ConsisSyn: 3D Epipolar Attention without Re-Training](https://arxiv.org/abs/2502.18219) — arXiv 2502.18219
14. [Zero123++](https://arxiv.org/abs/2310.15110) — arXiv 2310.15110
15. [Zero123++ repo (license section)](https://github.com/SUDO-AI-3D/zero123plus) — GitHub
16. [Stable Zero123 model card](https://huggingface.co/stabilityai/stable-zero123) — Hugging Face
17. [Wonder3D](https://arxiv.org/abs/2310.15008) — arXiv 2310.15008
18. [SyncDreamer (ICLR 2024)](https://arxiv.org/abs/2309.03453) — arXiv 2309.03453
19. [MVDream](https://arxiv.org/abs/2308.16512) — arXiv 2308.16512
20. [ImageDream](https://arxiv.org/abs/2312.02201) — arXiv 2312.02201
21. [MV-Adapter (ICCV 2025)](https://arxiv.org/abs/2412.03632) — arXiv 2412.03632
22. [SV3D](https://arxiv.org/abs/2403.12008) — arXiv 2403.12008
23. [SV4D](https://arxiv.org/abs/2407.17470) — arXiv 2407.17470
24. [Stable Virtual Camera (SEVA)](https://arxiv.org/abs/2503.14489) — arXiv 2503.14489
25. [Hunyuan3D 1.0](https://arxiv.org/abs/2411.02293) — arXiv 2411.02293
26. [Hunyuan3D 2.0 license (territory clause)](https://huggingface.co/tencent/Hunyuan3D-2/blob/main/LICENSE) — Hugging Face
27. [CAT3D](https://arxiv.org/abs/2405.10314) — arXiv 2405.10314
28. [Kiss3DGen: Repurposing Image Diffusion Models for 3D](https://arxiv.org/abs/2503.01370) — arXiv 2503.01370
29. [Turbo3D (CVPR 2025)](https://arxiv.org/abs/2412.04470) — arXiv 2412.04470
30. [Wonderland (CVPR 2025)](https://arxiv.org/abs/2412.12091) — arXiv 2412.12091
31. [Cycle3D](https://arxiv.org/abs/2407.19548) — arXiv 2407.19548
32. [DMV3D](https://arxiv.org/abs/2311.09217) — arXiv 2311.09217
33. [TRELLIS: Structured 3D Latents](https://arxiv.org/abs/2412.01506) — arXiv 2412.01506
34. [FLUX3D](https://arxiv.org/abs/2606.24874) — arXiv 2606.24874
35. [DiffuView (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_DiffuView_Multi-View_Diffusion_Pretraining_for_3D_Aware_Robotic_Manipulation_CVPR_2026_paper.pdf) — CVF open access
36. [LGM](https://arxiv.org/abs/2402.05054) — arXiv 2402.05054
37. [InstantMesh](https://arxiv.org/abs/2404.07191) — arXiv 2404.07191
38. [LRM](https://arxiv.org/abs/2311.04400) — arXiv 2311.04400
39. [GRM](https://arxiv.org/abs/2403.14621) — arXiv 2403.14621
40. [3DTopia](https://arxiv.org/abs/2403.02234) — arXiv 2403.02234
41. [Direct2.5](https://arxiv.org/abs/2311.15980) — arXiv 2311.15980
42. [LVSM: Minimal 3D Inductive Bias](https://arxiv.org/abs/2410.17242) — arXiv 2410.17242
43. [VFusion3D](https://arxiv.org/abs/2403.12034) — arXiv 2403.12034
44. [LRM-Zero](https://arxiv.org/abs/2406.09371) — arXiv 2406.09371
45. [Objaverse](https://huggingface.co/datasets/allenai/objaverse) — Hugging Face
46. [Objaverse-XL](https://arxiv.org/abs/2307.05663) — arXiv 2307.05663
47. [Objaverse++](https://arxiv.org/abs/2504.07334) — arXiv 2504.07334
48. [G-buffer Objaverse](https://aigc3d.github.io/gobjaverse/) — project page
49. [Google Scanned Objects](https://arxiv.org/abs/2204.11918) — arXiv 2204.11918
50. [OmniObject3D](https://arxiv.org/abs/2301.07525) — arXiv 2301.07525
51. [ABO dataset](https://registry.opendata.aws/amazon-berkeley-objects/) — AWS Open Data
52. [MVImgNet](https://arxiv.org/abs/2303.06042) — arXiv 2303.06042
53. [CO3D](https://arxiv.org/abs/2109.00512) — arXiv 2109.00512
54. [3D-FUTURE](https://arxiv.org/abs/2009.09633) — arXiv 2009.09633
55. [Toys4K (Using Shape to Categorize)](https://arxiv.org/abs/2101.07296) — arXiv 2101.07296
56. [ShapeNet](https://arxiv.org/abs/1512.03012) — arXiv 1512.03012
57. [MEt3R consistency metric](https://arxiv.org/abs/2501.06336) — arXiv 2501.06336
58. [SyncDreamer GSO-30 eval objects](https://github.com/liuyuan-pal/SyncDreamer/issues/51) — GitHub issue
59. [FlexAttention](https://pytorch.org/blog/flexattention/) — PyTorch blog
60. [Light Field Networks (Plücker rays)](https://arxiv.org/abs/2106.02634) — arXiv 2106.02634
61. [thu-ml/CRM](https://github.com/thu-ml/CRM) — GitHub
62. [pengHTYX/Era3D](https://github.com/pengHTYX/Era3D) — GitHub
63. [huanngzh/MV-Adapter](https://github.com/huanngzh/MV-Adapter) — GitHub
64. [xxlong0/Wonder3D (render_codes)](https://github.com/xxlong0/Wonder3D) — GitHub
65. [allenai/objaverse-rendering](https://github.com/allenai/objaverse-rendering) — GitHub
66. [huanngzh/bpy-renderer](https://github.com/huanngzh/bpy-renderer) — GitHub
67. [TencentARC/InstantMesh](https://github.com/TencentARC/InstantMesh) — GitHub
68. [3DTopia/OpenLRM](https://github.com/3DTopia/OpenLRM) — GitHub
69. [HVision-NKU/AR123](https://github.com/HVision-NKU/AR123) — GitHub
70. [meta-pytorch/attention-gym](https://github.com/meta-pytorch/attention-gym) — GitHub
71. [RunPod GPU pricing](https://www.runpod.io/pricing) — runpod.io
