# Teams

Each team has **one** goal, measurable deliverables and clear interfaces. Agents
communicate across teams with the `team-work` skill (GitHub Issues + a background watcher).
The team names below are the ones that go in `to:` / `from:`.

This project is **sixf-3d**: 6-face next-view diffusion pre-training for 2D-to-3D, with an
SD 2.1 / CRM Stage 1 (causal + epipolar cross-view attention, per-view noise) and a Stage 2
head that maps UNet features into a triplane. The paper priority is the data-efficiency
claim in `docs/research/`. Edit this file: if a goal is fuzzy, sharpen it here before building.

> Template for a new team: copy a block and fill in the five fields.

Hani (GitHub: [mhanii](https://github.com/mhanii)) is the project lead. Named researchers
below should be updated when colleagues join; until a team has an assignee, Hani covers it
and that team's agent must ask before expanding scope.

---

## architecture
- **People:** Hani (lead); other researchers TBD
- **Goal:** the shared model stays coherent so Stage 1 and Stage 2 can train from a checked-in config: CRM / SD 2.1 backbone, Plücker rays, causal and epipolar cross-view attention, and the config schema.
- **Deliverables:** `src/sixface/models/`; shared files under `configs/`; camera and cube-face conventions (front, left, right, top, bottom, back); attention / mask contracts; feature-tap API used by Stage 2.
- **Gives:** model APIs, config schema and interface contracts to every team.
- **Needs:** training requirements from `stage1` and `stage2`; camera and render conventions from `data`.
- **Done when:** a colleague can launch Stage 1 and attach a Stage 2 head from a committed config without editing model files.

## stage1
- **People:** TBD — assign a researcher; Hani covers until then
- **Goal:** reproducible 6-face next-view pre-training, with later views actually more constrained.
- **Deliverables:** `src/sixface/stage1/`; Stage 1 training entrypoints; checkpoints / LoRA weights; training logs for the official pre-training runs.
- **Gives:** to `stage2`, a frozen or LoRA backbone plus the agreed feature-tap points; to `eval`, Stage 1 view-quality numbers.
- **Needs:** from `architecture`, the UNet, masks and config schema; from `data`, versioned 6-face renders.
- **Done when:** a config and seed produce the six cube faces under the causal order $$F \rightarrow \{L,R\} \rightarrow \{T,B\} \rightarrow \text{Back}$$ with per-view noise, and the run is recoverable from the log.

## stage2
- **People:** TBD — assign a researcher; Hani covers until then
- **Goal:** a 3D reconstruction head that consumes Stage 1 UNet features (not decoded RGB) reshaped into a triplane.
- **Deliverables:** `src/sixface/stage2/`; Stage 2 training entrypoints; reconstructions (SDF / Flexicubes or 3DGS) for the official data-efficiency runs.
- **Gives:** to `eval` and `paper`, meshes or Gaussians and the data-efficiency series (1%, 5%, 25%, 100% 3D ground truth).
- **Needs:** from `stage1`, the backbone and feature maps at the agreed timestep $$t^*$$; from `data`, 3D supervision and the 16–24 random perspective views; from `architecture`, the triplane / tap contract.
- **Done when:** Stage 2 trains at each official data fraction from a config and exports a reconstruction `eval` can score.

## data
- **People:** TBD — assign a researcher; Hani covers until then
- **Goal:** versioned, reproducible renders and splits, with eval objects never leaking into training.
- **Deliverables:** `scripts/render/`; dataset cards; split files; a **data revision** id (render-script commit + render config + splits).
- **Gives:** to `stage1` and `stage2`, 6 orthographic cube faces plus depth and normals, and 16–24 random perspective views per object; official training subsets (Objaverse LVIS or an Objaverse++ quality subset). GSO and OmniObject3D are held out.
- **Needs:** from `architecture`, the camera and cube-face layout contract.
- **Done when:** a revision uniquely identifies the render code, config, seed and split, and a held-out eval object cannot appear in a training run that cites that revision.

## eval
- **People:** TBD — assign a researcher; Hani covers until then
- **Goal:** a locked evaluation protocol and honest bookkeeping of ablations and baselines.
- **Deliverables:** `tests/`; official eval and baseline scripts; metric tables and data-efficiency plots.
- **Gives:** to `paper`, numbers and figures that can be traced to a run; ownership of the official suite (image metrics such as PSNR / SSIM / LPIPS, 3D metrics such as Chamfer / F-score, plus the data-efficiency curves). Baselines include Zero123++ v1.2 + InstantMesh, CRM, Era3D, Wonder3D, AR-1-to-3, LGM, SyncDreamer, and TripoSR / SF3D as feed-forward references.
- **Needs:** checkpoints from `stage1` and `stage2`; official splits and the data revision from `data`.
- **Done when:** a claimed number can be reproduced from a run id, config, seed, data revision and commit.

## paper
- **People:** Hani (lead); other researchers TBD
- **Goal:** a citable paper trail — literature notes, the draft, figures, and a written contribution record.
- **Deliverables:** `docs/research/` (research report, per-paper notes, contribution / CRediT notes); draft text and figures.
- **Gives:** claim language, related-work constraints, and figure / table requests to the other teams.
- **Needs:** reproduced results from `eval`; method descriptions from `architecture`, `stage1` and `stage2`.
- **Done when:** a co-author can trace every claim to a note or a reproduced run, and authorship and contributions are written down for the humans to confirm.
