# IS 755 Project Overview — Interaction-Aware Vehicle Position Reconstruction and Trajectory Forecasting under Missing Observations

**Course:** IS 755 Advanced Artificial Intelligence  
**Team Vision:** Vamsi and Sriman  
**Frozen Protocol Client Date:** November 8, 2026 (`external_scores_opened` locked before external evaluation)  

> **50-Word Project Summary**  
> We tested whether learned neighbor weighting beats distance weighting when reconstructing and forecasting vehicles after 0–2 s observation gaps. On audited Waymo data, we built a strict causal pipeline and benchmarked 14 methods across 51 runs. Learned versus distance GRU proved inconclusive (−0.004 m); Scene Attention and CVAE performed best (1.19 m ADE).

---

## 1. Executive Summary & Headline Outcomes

Autonomous driving perception stacks can experience transient tracking dropouts or missing observations right before trajectory forecasting. In this comparative study, we evaluate **14 compact forecasting variants** on a joint **terminal gap position reconstruction and 3.0 s trajectory forecasting task** using audited **Waymo Open Motion Dataset (WOMD)** records under a strict causal pipeline (cutoff at index `40`, forecast horizon indices `41–70`).

Across **2 non-learned kinematic baselines** (`cv`, `ca`) and **12 trainable neural families** (**3 seeds × 18 epochs = 36 primary fits**, plus **15 retrained context ablations = 51 fitted CPU runs**), our main findings are:

1. **Primary Hypothesis (Inconclusive / Null):** On the prespecified contrast testing whether learned neighbor weighting improves 1.0 s gap-end position reconstruction over fixed inverse-distance weighting inside a matched GRU (`learned_gru − distance_gru` across `284` external source groups / `561` targets), the difference was **−0.003572 m** (`95% source-cluster bootstrap CI [−0.010235, +0.003186] m`). The interval crosses zero, so the dataset and fitted seeds do not resolve a clear advantage for learned weighting over distance weighting.
2. **Frozen Validation Selection (`scene_attention`):** Choosing a single architecture using mean 3-seed validation utility (`pointADE` across all 4 gaps + `gapEndErr` across the 3 nonzero gaps) before external scoring selected **`scene_attention`** (`1.5244` vs. `conditional_vae` `1.5466`, `latent_attention` `1.6120`, `transformer` `1.7491`, `distance_gru` `1.7564`, `learned_gru` `1.7580`).
3. **External 1.0 s Benchmark Performance:** On the separately reserved external validation sample (`2,244` target/mask pairs across `561` targets / `284` source groups), **`scene_attention`** achieved **1.189 m point ADE** (`−35.4%` vs. Constant Velocity's **1.842 m**, exploratory Holm-adjusted approximate centered-bootstrap $p = 0.0006$), **2.517 m point FDE**, **0.597 m oracle minADE6**, and **1.070 m energy score**. **`conditional_vae`** matched point ADE (**1.190 m**) and recorded the lowest 1.0 s gap-end error (**0.196 m** vs. `scene_attention`'s **0.219 m** and `cv`'s **0.315 m**).
4. **Negative Diffusion Result:** Under the shared 18-epoch / hidden-width-48 CPU protocol, **`trajectory_diffusion`** degraded external 1.0 s point ADE severely (**3.450 m**, worse than `cv`'s **1.842 m**), remaining preserved verbatim as a negative empirical result.
5. **Context Ablations (5 Controls, 15 Retrained Fits):** Removing neighbors (`no_neighbors`, `0/32` → `1.2139 m`) or maps (`no_maps`, `8/0` → `1.2188 m`), or expanding caps up to `16/64` (`1.1728 m`), produced small shifts (`−0.0166 m` to `+0.0295 m`, all exploratory Holm-adjusted $p = 1.0$).

---

## 2. Motivation & Problem Formulation

When a previously tracked vehicle loses observations just before prediction time, naive constant-velocity extrapolation can mispredict braking or turning maneuvers. Neighbor motion and static lane geometry may help reconstruct missing states, though neighboring vehicles can also introduce distraction or noise. This project evaluates whether learned relational weighting beats fixed distance weighting, and characterizes how recurrent, attention, TCN, GAT, Perceiver-style latent attention, CVAE, and residual diffusion mechanisms behave under a unified causal protocol and bounded CPU compute.

### Causal Windowing & Imposed Terminal Gaps

Each scenario provides 21 observed target states immediately before an imposed contiguous terminal gap ending at the shared prediction cutoff **index `40`** (all ranges zero-based and inclusive, driven by actual record timestamps):

| Gap Setting ($G$) | Observed Target Indices | Hidden Missing-Gap Indices | Forecast Horizon Indices | Task Scope |
| :---: | :---: | :---: | :---: | :--- |
| **`0.0 s`** | `20–40` | *None* | `41–70` | Pure `3.0 s` forecasting baseline |
| **`0.5 s`** | `15–35` | `36–40` | `41–70` | `0.5 s` terminal reconstruction + `3.0 s` forecast |
| **`1.0 s`** | `10–30` | `31–40` | `41–70` | `1.0 s` terminal reconstruction + `3.0 s` forecast (Primary) |
| **`2.0 s`** | `0–20` | `21–40` | `41–70` | `2.0 s` terminal reconstruction + `3.0 s` forecast |

> Larger gaps shift the 21-step observed target window earlier, so cross-gap comparisons reflect both history shift and gap staleness.

### Coordinates, Inputs & Causal Boundaries

- **Target Frame:** Normalized to the target vehicle's **last observed** position `(x, y)` and heading before the gap.
- **State Tensor:** `agent_state = [local_x, local_y, local_vx, local_vy, sin(local_heading), cos(local_heading)]`, paired with per-step validity masks and actual elapsed timestamps (`dt`).
- **Context Caps (`8 / 32` Primary):** Up to `8` nearest valid neighboring agents within `50 m` at the target's last observed frame (IDs frozen across the gap; newly appearing tracks during the gap are excluded rather than leaked) and `32` nearest lane-centerline positions with tangent directions.
- **Permitted Information Guardrails:** At reconstruction step `t`, models receive only the observed target prefix, static map geometry, contemporary neighbor states through `t`, and previous step estimates. Future target labels, future neighbor states after index `40`, camera/LiDAR, traffic signals, and curated interaction labels are never exposed. Behavioral tests in [`tests/test_data.py`](tests/test_data.py) verify future-label and later-evidence invariance.
- **Shared Kinematic Gap Rollout:** Attention and generative models share a learned acceleration kinematic rollout over the missing interval:
  $$\hat{p}(t) = \hat{p}(t-1) + \hat{v}(t-1)\Delta t + \tfrac{1}{2}\hat{a}(t)\Delta t^2, \qquad \hat{v}(t) = \hat{v}(t-1) + \hat{a}(t)\Delta t$$
  *(Note: masks withhold offline annotation labels rather than modeling physical LiDAR ray-casting occlusions `[2, 3]`.)*

---

## 3. Dataset, Auditing & Split Provenance

### Local WOMD Corpus & Partitioning

The verified local registered store contains **56 TFRecord files** totaling **16.784 GiB** (`18,732` serialized records) from **WOMD v1.3.1** (`scenario/Scenario` and `map.proto` schemas `[1, 8, 9, 10]`). Raw TFRecords are omitted from the repository/package due to Waymo's dataset license (`docs/data_access.md`).

To prevent leakage against the earlier inspected development pilot (first four shards, where learned-minus-distance endpoint error had been `+0.0166 m`, 95% CI `[+0.0048, +0.0282] m`), the final suite uses fresh **~20 s source shards `00004–00019`** (`2` malformed records excluded for track/timestamp-length mismatch) split by a frozen hash-based **80/20** assignment for train/tuning, plus a **separately reserved official validation shard** for external evaluation:

| Partition | Source Provenance | Parsed Records | Contributing Groups | Target Instances | Target / Mask Pairs (`×4`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Training** | Shards `00004–00019` (80% hash split) | `918` | `901` | `1,783` | **`7,132`** |
| **Tuning Validation** | Shards `00004–00019` (20% hash split) | `245` | `239` | `468` | **`1,872`** |
| **External Test** | Reserved official validation file | `286` | `284` | `561` | **`2,244`** |

- **Eligibility & Sampling:** Targets require non-recording vehicles with valid annotations throughout indices `0–70`, capped at **at most 2 eligible vehicles per source** by ID hash without future-motion sorting.
- **Overlap Screening (`src/is755_motion/overlap.py`):** Screened `1,449` final-cohort records using moving-track quantized position/velocity fingerprints and connected-component grouping. Found `0` cross-partition overlaps and `1` multi-record component inside external test (windows at a 50-state offset kept in one cluster for bootstrap uncertainty).
- **Sampling Population Shift:** Capping at 2 vehicles per source shifts the moving-vehicle fraction (speed $\ge 1\text{ m/s}$ at shared observed index `20`) from `25.5%` among all `18,550` eligible fit/tune vehicles to `41.0%` (`922 / 2,251`) selected targets, and from `27.7%` among all `4,800` eligible external vehicles to `41.2%` (`231 / 561`) selected targets. Inverse-inclusion vehicle weighting is therefore reported alongside main cohort metrics.
- **Cutoff Distinction:** Official WOMD leaderboard benchmarks use cutoff index `10` (`1.1 s` history + `8.0 s` future); our cutoff `40` + `3.0 s` horizon is **not** comparable to official WOMD leaderboard scores.

---

## 4. Methodology & All 14 Benchmarked Architectures

### Matched GRU Weighting Contrast (`equal_gru` vs. `distance_gru` vs. `learned_gru`)

To test whether learned social relevance improves missing-interval reconstruction beyond proximity `[5]`, five recurrent models share identical backbone hidden width (`48`), parameter shapes (`97,161` allocated tensors), masks, targets, seeds, and optimizer budgets:

- **`distance_gru`:** Aggregates available neighbors using normalized inverse distance from the previous target estimate: $w_j \propto 1 / (1 + d_{ij})$.
- **`learned_gru`:** Computes attention logits via a small scoring MLP over recurrent hidden states and relative kinematics:
  $$e_{ij}(t) = \text{MLP}\big([h_i(t-1),\, h_j(t),\, \Delta xy_{ij}(t),\, \Delta v_{xy,ij}(t)]\big), \quad \alpha_{ij}(t) = \text{masked\_softmax}_j\big(e_{ij}(t)\big), \quad c_i(t) = \sum_j \alpha_{ij}(t)\,\text{value}_j(t)$$

Per `artifacts/final/external/runtime.json`, `target_gru`, `target_map_gru`, `equal_gru`, and `distance_gru` allocate unused interaction/map parameter tensors for structural parity that remain disconnected from autograd (`grad = None`), while `conditional_vae` and `trajectory_diffusion` retain unattached ranked forecast heads (`parameters_connected_to_training_objective` vs. `parameters_allocated` disclosed in Section 6B).

### Selected Architecture Dataflow: Scene Attention (`scene_attention`)

```mermaid
flowchart LR
    T["Observed Target Prefix (21 steps) + Gap"] --> TP["Prefix-Only Attention Pooling (d=48)"]
    N["Up to 8 Neighbors (Within 50 m, Masked)"] --> ST["Per-Step Scene Transformer (Target + Neighbors + Lanes)"]
    M["Up to 32 Nearest Lane Points + Tangents"] --> ST
    TP --> ST
    ST -->|"Target-State Query Cross-Attention"| ROLL["Physical Acceleration Gap Rollout (k+1..40)"]
    ROLL --> DEC["6 Scored Future Modes (41..70) + Mode Logits"]
```

### Complete Inventory of All 14 Benchmarked Methods

| # | Model Identifier | Source Module | Actual Implemented Mechanism | Point Forecast Rule (`K`) | Active Params (Allocated) |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | `cv` | [`models.py`](src/is755_motion/models.py) | Constant velocity extrapolation from last observed position & velocity using actual `dt` | Deterministic (`K=1`) | `0` (`0`) |
| 2 | `ca` | [`models.py`](src/is755_motion/models.py) | Least-squares unclipped acceleration fit over last 5 observed velocities & timestamps | Deterministic (`K=1`) | `0` (`0`) |
| 3 | `target_gru` | [`models.py`](src/is755_motion/models.py) | Target-history GRU ablation removing neighbors & map context | Highest mode logit (`K=6`) | `79,064` (`97,161`) |
| 4 | `target_map_gru` | [`models.py`](src/is755_motion/models.py) | Target-history GRU + static map encoding; removes neighbors | Highest mode logit (`K=6`) | `81,656` (`97,161`) |
| 5 | `equal_gru` | [`models.py`](src/is755_motion/models.py) | Matched GRU + map + uniform normalized pooling over available neighbors | Highest mode logit (`K=6`) | `92,264` (`97,161`) |
| 6 | `distance_gru` | [`models.py`](src/is755_motion/models.py) | Matched GRU + map + normalized `1 / (1 + d)` neighbor distance weighting | Highest mode logit (`K=6`) | `92,264` (`97,161`) |
| 7 | `learned_gru` | [`models.py`](src/is755_motion/models.py) | Matched GRU + map + learned MLP softmax neighbor weighting | Highest mode logit (`K=6`) | `97,161` (`97,161`) |
| 8 | `transformer` | [`attention.py`](src/is755_motion/attention.py) | Hybrid encoder: causal target-history Transformer + recurrent neighbor/gap rollout | Highest mode logit (`K=6`) | `125,385` (`125,385`) |
| 9 | **`scene_attention`** | [`attention.py`](src/is755_motion/attention.py) | Prefix temporal attention pooling + per-step scene Transformer + target-state query | Highest mode logit (`K=6`) | **`99,321`** (`99,321`) |
| 10 | `tcn_scene` `[11]` | [`advanced.py`](src/is755_motion/advanced.py) | 4 depthwise-separable causal TCN blocks (kernel 3, dilations 1/2/4/8, RF=31) + scene fusion | Highest mode logit (`K=6`) | `88,472` (`88,472`) |
| 11 | `graph_attention` `[12]` | [`advanced.py`](src/is755_motion/advanced.py) | 2 directed multihead GAT layers with relative pos/vel edge bias + pooled map fusion | Highest mode logit (`K=6`) | `102,977` (`102,977`) |
| 12 | `latent_attention` `[13]` | [`advanced.py`](src/is755_motion/advanced.py) | Perceiver-style 8 learned latent queries compressing target/neighbor/map tokens | Highest mode logit (`K=6`) | `99,801` (`99,801`) |
| 13 | `conditional_vae` `[14]` | [`generative.py`](src/is755_motion/generative.py) | Conditional Gaussian prior/posterior (`16`-dim latent, $\beta = 0.01 \min(\text{epoch}/5, 1)$) over 10 m-scaled residuals | Mean of 6 fixed samples (`K=6`) | `111,735` (`161,853`) |
| 14 | `trajectory_diffusion` `[15–17]` | [`generative.py`](src/is755_motion/generative.py) | 32-step cosine DDPM/DDIM (`eta=0`) residual denoiser with `[-8, 8]` (`±80 m`) clamping | Mean of 6 fixed samples (`K=6`) | `145,655` (`195,773`) |

---

## 5. Frozen Training Budget, Selection & Statistical Protocol

All settings were frozen in `artifacts/final/protocol.json` before evaluating external predictions (`external_scores_opened = false`):

- **Optimization & Hardware:** `18` epochs max, `batch_size = 128`, `hidden = 48`, `Adam` (`lr = 0.001`), gradient clipping at norm `5.0`, seeds `0, 1, 2`, executed on CPU (`Darwin 27.2.0` / `arm64`, 12 logical CPUs, `2` PyTorch intra-op threads per fit; `Python 3.15.2`, `PyTorch 2.15.0`, `NumPy 2.5.4`).
- **Validation Selection Utility:** Best checkpoint per seed and frozen architecture winner across seeds were chosen by minimum tuning-validation utility:
  $$\text{ValUtility} = \frac{1}{4}\sum_{G \in \{0.0, 0.5, 1.0, 2.0\}} \text{pointADE}(G) \;+\; \frac{1}{3}\sum_{G \in \{0.5, 1.0, 2.0\}} \text{gapEndErr}(G)$$
- **Metric Semantics & Multiplicity Discipline (`artifacts/final/analysis/statistical_comparisons.json`):**
  - *Primary Test:* `learned_gru − distance_gru` on **1.0 s gap-end error**, using **2,000 paired source-cluster bootstrap draws** (`284` lexicographically sorted clusters).
  - *Exploratory Family:* `12` neural-minus-`cv` contrasts on **1.0 s point ADE**, using **20,000 paired source-cluster bootstrap draws** (seed `2026`), two-sided centered-null approximate $p$-values, and **Holm step-down adjustment**. Nominal `95%` intervals are unadjusted.
  - *Decision & Uncertainty Metrics:* Ranked models select their **highest-logit mode** for point ADE/FDE; unranked generative models use the **mean of 6 fixed samples** for point ADE/FDE and fixed sample #1 for `ade_selected`. **minADE6** is oracle minimum over `K=6` (or `K=1` for `cv`/`ca`). **Energy score** uses whole-path Euclidean distance normalized by $\sqrt{30}$ with predicted categorical weights or equal unranked weights.

---

## 6. Complete Verified Results

### A. Primary Hypothesis Test & Validation Leaderboard

- **Primary Contrast (`learned_gru − distance_gru`, 1.0 s gap-end error):**
  - Estimate: **−0.003572 m** (`95% CI: [−0.010235, +0.003186] m`, `284` source clusters, `2,000` bootstrap draws) → **statistically unresolved**.
- **Frozen Validation Leaderboard (Mean Val Utility across 3 Seeds, Selected Epochs):**
  1. **`scene_attention`**: **`1.5244`** `[17, 17, 18]` — *Validation Winner*
  2. `conditional_vae`: `1.5466` `[13, 18, 11]`
  3. `latent_attention`: `1.6120` `[18, 18, 18]`
  4. `transformer`: `1.7491` `[18, 18, 18]`
  5. `distance_gru`: `1.7564` `[18, 18, 17]`
  6. `learned_gru`: `1.7580` `[18, 18, 18]`
  7. `target_gru`: `1.7741` `[16, 17, 16]`
  8. `tcn_scene`: `1.7940` `[18, 18, 18]`
  9. `graph_attention`: `1.7952` `[14, 16, 15]`
  10. `equal_gru`: `1.8275` `[18, 18, 14]`
  11. `target_map_gru`: `1.8792` `[18, 17, 11]`
  12. `trajectory_diffusion`: `3.9319` `[6, 6, 5]`

### B. All 14 Models on Held-Out External Evaluation (1.0 s Gap)

Combined from `artifacts/final/external/final_metrics_1s.csv`, `statistical_comparisons.json`, and `runtime.json` (`561` targets / `284` clusters, batch-64 CPU audit on seed 0 checkpoints):

| Rank | Model | Gap-End (m) | Point ADE (m) | Point FDE (m) | minADE6 (m) | Energy (m) | Point ADE vs. CV (`95% CI`, Holm $p$) | CPU Batch-64 Latency (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **1** | **`scene_attention`** | `0.219` | **`1.189`** | **`2.517`** | **`0.597`** | **`1.070`** | `−0.6525 [−0.8288, −0.4841]` ($0.0006$) | `52.87` (`0.826`/ex) |
| **2** | **`conditional_vae`** | **`0.196`** | `1.190` | `2.543` | `0.712` | `1.122` | `−0.6519 [−0.8122, −0.4992]` ($0.0006$) | `53.68` (`0.839`/ex) |
| **3** | `latent_attention` | `0.233` | `1.256` | `2.661` | `0.625` | `1.117` | `−0.5858 [−0.7595, −0.4214]` ($0.0006$) | `22.84` (`0.357`/ex) |
| **4** | `transformer` | `0.250` | `1.293` | `2.683` | `0.676` | `1.138` | `−0.5486 [−0.7273, −0.3808]` ($0.0006$) | `23.10` (`0.361`/ex) |
| **5** | `learned_gru` | `0.240` | `1.348` | `2.820` | `0.664` | `1.146` | `−0.4941 [−0.6824, −0.3150]` ($0.0006$) | `20.40` (`0.319`/ex) |
| **6** | `distance_gru` | `0.244` | `1.373` | `2.856` | `0.678` | `1.145` | `−0.4687 [−0.6380, −0.3108]` ($0.0006$) | `17.07` (`0.267`/ex) |
| **7** | `graph_attention` | `0.299` | `1.378` | `2.861` | `0.711` | `1.253` | `−0.4640 [−0.6156, −0.3203]` ($0.0006$) | `31.43` (`0.491`/ex) |
| **8** | `equal_gru` | `0.258` | `1.431` | `2.984` | `0.690` | `1.191` | `−0.4111 [−0.5813, −0.2522]` ($0.0006$) | `16.91` (`0.264`/ex) |
| **9** | `target_gru` | `0.249` | `1.446` | `3.127` | `0.643` | `1.220` | `−0.3963 [−0.5221, −0.2758]` ($0.0006$) | `14.07` (`0.220`/ex) |
| **10** | `tcn_scene` | `0.269` | `1.447` | `3.041` | `0.665` | `1.241` | `−0.3945 [−0.5501, −0.2451]` ($0.0006$) | `18.87` (`0.295`/ex) |
| **11** | `target_map_gru` | `0.265` | `1.478` | `3.120` | `0.690` | `1.283` | `−0.3644 [−0.5081, −0.2295]` ($0.0006$) | `14.51` (`0.227`/ex) |
| **12** | `ca` | `0.263` | `1.712` | `3.807` | `1.712` *(K=1)* | `2.019` | Reference kinematic | `0.11` (`0.002`/ex) |
| **13** | `cv` | `0.315` | `1.842` | `3.874` | `1.842` *(K=1)* | `2.135` | Baseline (`0.000`) | `0.07` (`0.001`/ex) |
| **14** | `trajectory_diffusion` | `0.224` | `3.450` | `6.234` | `3.165` | `3.364` | `+1.6081 [+1.4030, +1.8085]` ($0.0006$) | `61.89` (`0.967`/ex) |

> **Accuracy–Efficiency Trade-off:** `latent_attention` (`22.84 ms`) and `transformer` (`23.10 ms`) run over `2.2×` faster than `scene_attention` (`52.87 ms`) and `conditional_vae` (`53.68 ms`) while preserving most of the forecast improvement over kinematic baselines.

### C. Scaling Across Gap Durations (`0.0 s` → `2.0 s`)

From `artifacts/final/external/metrics.csv`:

| Model | `0.0 s` Pt ADE | `0.5 s` Gap-End / Pt ADE | `1.0 s` Gap-End / Pt ADE | `2.0 s` Gap-End / Pt ADE |
| :--- | :---: | :---: | :---: | :---: |
| `cv` | `0.824 m` | `0.120 / 1.364 m` | `0.315 / 1.842 m` | `1.006 / 3.107 m` |
| `ca` | `0.690 m` | `0.111 / 1.352 m` | `0.263 / 1.712 m` | `0.842 / 2.933 m` |
| `distance_gru` | `0.726 m` | `0.104 / 1.062 m` | `0.244 / 1.373 m` | `0.770 / 2.407 m` |
| `learned_gru` | `0.715 m` | `0.103 / 1.073 m` | `0.240 / 1.348 m` | `0.785 / 2.348 m` |
| `latent_attention` | `0.628 m` | `0.100 / 0.978 m` | `0.233 / 1.256 m` | `0.765 / 2.291 m` |
| **`scene_attention`** | **`0.580 m`** | `0.098` / **`0.913 m`** | `0.219` / **`1.189 m`** | `0.696` / **`2.096 m`** |
| **`conditional_vae`** | `0.637 m` | **`0.092`** / `0.933 m` | **`0.196`** / `1.190 m` | **`0.657`** / `2.182 m` |
| `trajectory_diffusion` | `3.251 m` | `0.099 / 3.285 m` | `0.224 / 3.450 m` | `0.752 / 4.318 m` |

### D. Retrained Context Ablations on `scene_attention` (`15` Fits)

From `artifacts/final/analysis/ablation_comparison.json` (`3` seeds × `18` epochs per variant, identical cohorts):

| Variant | Neighbors / Map Cap | 1 s Pt ADE (Mean ± SD) | 1 s Gap-End (m) | 1 s minADE6 (m) | Diff vs. `8/32` (`95% CI`, Holm $p$) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`main`** | `8 / 32` | `1.1893 ± 0.0187` | `0.2188` | `0.5973` | Reference |
| `no_neighbors` | `0 / 32` | `1.2139 ± 0.0572` | `0.2268` | `0.6091` | `+0.0246 [−0.0588, +0.1087]` ($p=1.0$) |
| `no_maps` | `8 / 0` | `1.2188 ± 0.0273` | `0.2227` | `0.5916` | `+0.0295 [−0.0176, +0.0782]` ($p=1.0$) |
| `context16_32` | `16 / 32` | `1.1908 ± 0.0437` | `0.2088` | `0.5836` | `+0.0014 [−0.0638, +0.0662]` ($p=1.0$) |
| `context8_64` | `8 / 64` | `1.1774 ± 0.0659` | `0.2192` | `0.6044` | `−0.0120 [−0.0575, +0.0335]` ($p=1.0$) |
| `context16_64` | `16 / 64` | `1.1728 ± 0.0348` | `0.2112` | `0.6116` | `−0.0166 [−0.0728, +0.0405]` ($p=1.0$) |

### E. Moving, Maneuver, Density & Sampling Sensitivity Breakdown (`1.0 s` Gap)

From `artifacts/final/external/summary.json`:

| Cohort / Stratum | `n` | `cv` Pt ADE / End | `distance_gru` | `learned_gru` | `scene_attention` | `conditional_vae` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Slow / Stationary** | `330` | `0.514 / 0.083 m` | `0.565 / 0.111 m` | `0.575 / 0.112 m` | **`0.433`** `/ 0.080 m` | `0.453 /` **`0.070 m`** |
| **Moving Vehicles** | `231` | `3.739 / 0.646 m` | `2.527 / 0.433 m` | `2.451 / 0.422 m` | `2.270 / 0.417 m` | **`2.243`** `/` **`0.376 m`** |
| **Turning** | `28` | `7.276 / 1.123 m` | `5.211 / 0.844 m` | `5.441 / 0.839 m` | `4.423 / 0.647 m` | **`4.043`** `/` **`0.499 m`** |
| **Braking** | `70` | `4.492 / 0.712 m` | `2.367 / 0.368 m` | **`2.077`** `/` **`0.339 m`** | `2.124 / 0.373 m` | `2.179 / 0.367 m` |
| **Other Moving** | `133` | `2.597 / 0.512 m` | `2.046 / 0.380 m` | `2.019 / 0.378 m` | **`1.893`** `/ 0.392 m` | `1.899 /` **`0.355 m`** |
| **Crowded Scenes** | `523` | `1.819 / 0.312 m` | `1.355 / 0.240 m` | `1.311 / 0.236 m` | `1.168 / 0.216 m` | **`1.164`** `/` **`0.191 m`** |
| **Sparse Scenes** | `38` | `2.163 / 0.353 m` | `1.616 / 0.285 m` | `1.852 / 0.288 m` | **`1.483`** `/` **`0.262 m`** | `1.544 / 0.267 m` |
| **Inverse-Inclusion Weighted** | `561` | `1.249 / 0.209 m` | `1.016 / 0.176 m` | `0.998 / 0.173 m` | **`0.799`** `/ 0.145 m` | `0.804 /` **`0.127 m`** |

---

## 7. Repository Map, Verification & Reproduction Guide

### Directory Layout

- [`src/is755_motion/`](src/is755_motion/): Library modules — [`data.py`](src/is755_motion/data.py) (causal parsing & TFRecord extraction), [`overlap.py`](src/is755_motion/overlap.py) (leakage & cluster screening), [`models.py`](src/is755_motion/models.py) (`cv`, `ca`, and 5 matched GRUs), [`attention.py`](src/is755_motion/attention.py) (`transformer`, `scene_attention`), [`advanced.py`](src/is755_motion/advanced.py) (`tcn_scene`, `graph_attention`, `latent_attention`), [`generative.py`](src/is755_motion/generative.py) (`conditional_vae`, `trajectory_diffusion`).
- [`scripts/`](scripts/): Experimental pipeline — `audit_final_data.py`, `audit_development_overlap.py`, `prepare_final_data.py`, `run_final_suite.py`, `run_final_experiments.py`, `freeze_final_selection.py`, `run_final_ablations.py`, `final_statistics.py`, `analyze_final_results.py`, `reproduce_final.py`, `predict_final.py`, `build_final_report.py`, `package_final_project.py`.
- [`tests/`](tests/): Automated verification suite covering causal masking boundaries, overlap screening, model forward/gradient behavior, protocol integrity, statistical calculations, and reporting (`test_data.py`, `test_overlap.py`, `test_models.py`, `test_attention.py`, `test_advanced.py`, `test_generative.py`, `test_final_protocol.py`, `test_final_statistics.py`, `test_reporting.py`).
- [`artifacts/final/`](artifacts/final/): Saved protocol locks (`protocol.json`, `selection_frozen.json`), 51 training run checkpoints/logs, external evaluation outputs (`final_metrics_1s.csv`, `metrics.csv`, `runtime.json`, `summary.json`), and bootstrap outputs (`statistical_comparisons.json`, `ablation_comparison.json`).
- [`inference/`](inference/): Standalone CPU inference package (`scene_attention_seed0.pt`, [`IS755_Inference.ipynb`](inference/IS755_Inference.ipynb), `notebook_trial.json`).
- [`docs/`](docs/): Final academic report, professor feedback response, defense guide, independent reviews, and bibliography ([`references.bib`](docs/references.bib)).
- [`notebooks/`](notebooks/) & [`output/`](output/): Executed final notebook (`IS755_Final_Project.ipynb`), PDF report ([`IS755_Final_Project_Report.pdf`](output/pdf/IS755_Final_Project_Report.pdf)), figures, presentation assets, and release `.zip` + `.sha256` bundles.

### Verification & Reproduction Commands

Environment locked in [`requirements-lock.txt`](requirements-lock.txt) (`Python 3.15.2`, `PyTorch 2.15.0`, `NumPy 2.5.4`):

```bash
# 1. Install locked dependencies & editable package
pip install -r requirements-lock.txt
pip install --no-deps -e .

# 2. Verify saved external & statistical outputs (works without WOMD TFRecords)
python3 scripts/reproduce_final.py --mode verify

# 3. Run standalone CPU inference on saved checkpoint
python3 scripts/predict_final.py --input-json inference/notebook_trial.json

# 4. Run full automated test suite
pytest -q
```

---

## 8. Deliverables & Presentations

| Deliverable Type | Location / URL | Notes |
| :--- | :--- | :--- |
| **Final PDF Report & Markdown** | [`output/pdf/IS755_Final_Project_Report.pdf`](output/pdf/IS755_Final_Project_Report.pdf), [`docs/final_report.md`](docs/final_report.md) | Complete academic report matching saved artifacts |
| **Executed Master Notebook** | [`notebooks/IS755_Final_Project.ipynb`](notebooks/IS755_Final_Project.ipynb) | Saved execution metadata in `IS755_Final_Project.execution.json` |
| **Standalone Inference Notebook** | [`inference/IS755_Inference.ipynb`](inference/IS755_Inference.ipynb) | Bundles `scene_attention_seed0.pt` & trial JSON |
| **Defense & Speaker Notes** | [`docs/PROJECT_DEFENSE_GUIDE.md`](docs/PROJECT_DEFENSE_GUIDE.md), [`docs/presentation_speaker_notes.md`](docs/presentation_speaker_notes.md) | Q&A defense prep, claim limits & slide notes |
| **Release Archive** | [`output/IS755_Final_Project_Package.zip`](output/IS755_Final_Project_Package.zip) | Bundled deliverables with `.sha256` checksum |
| **Google Slides — Minimalist Aesthetic Deck** | [Minimalist Korean Aesthetic Deck](https://docs.google.com/presentation/d/1D9SFzB_Heyb5e4sDtBCtOAXKVfvspyAoLkgbSIgIx0s/edit) | 9 native-vector slides styled after Slidesgo Minimalist Korean Aesthetic |
| **Google Slides — Tech Startup Dark Deck** | [Tech Startup Dark Deck](https://docs.google.com/presentation/d/1kA84H0XUO3TUc78tPyfS9USXX-Sz2Zo109yAlJ35E_I/edit) | 9 native-vector aurora dark-mode slides (animations disabled) |

---

## 9. Honest Scope Limits & Team Attribution

### Explicit Non-Claims & Boundaries
- **Not Official WOMD Leaderboard Comparable:** Our cutoff `40` (`2.1 s` history + `3.0 s` future, evaluated across `0–2 s` terminal gaps) differs from the official WOMD challenge index `10` (`1.1 s` history + `8.0 s` future).
- **Masking Proxy vs. Physical Occlusion:** Contiguous terminal gaps withhold valid offline annotations while contemporary neighbor annotations remain available; this does not certify physical LiDAR occlusion completion or online sensor-tracker recovery.
- **Statistical Generalization Limits:** Non-random convenience shards, 2-per-source capping, complete-label filtering, conditional 3-seed bootstrap inference, and unadjusted nominal 95% confidence intervals limit generalization beyond this audited dataset.
- **No Unverified Claims:** We do not claim novel state-of-the-art architectures, exact reproductions of published large models (`Wayformer`, `AgentFormer`, `Scene Informer`, `Perceiver`), calibrated probability estimates, causal neighbor attribution, or closed-loop deployment safety.

### Team Attribution
- **Planned Proposal Role Split (`docs/final_report.md`):**
  - **Sriman:** Data preparation, EDA, masks, baselines, evaluation, dataset/results sections.
  - **Vamsi:** Encoders, interaction model, reconstruction/decoding, training, related work/methods.
  - **Both:** Cross-review, interpretation, report, and presentation. All quantitative figures trace directly to saved deterministic outputs in `artifacts/final/`.

---

## 10. References

1. **Ettinger, S., Cheng, S., Caine, B., Liu, C., Zhao, H., Pradhan, S., Chai, Y., Sapp, B., Qi, C. R., Zhou, Y., Yang, Z., Chouard, A., Sun, P., Ngiam, J., Vasudevan, V., McCauley, A., Shlens, J., & Anguelov, D. (2021).** *Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset.* ICCV 2021. https://arxiv.org/abs/2104.10133
2. **Krueger, M., Palmer, P., Diehl, C., Osterburg, T., & Bertram, T. (2022).** *Recognition Beyond Perception: Environmental Model Completion by Reasoning for Occluded Vehicles.* IEEE Robotics and Automation Letters, 7(4), 10999–11006. https://doi.org/10.1109/LRA.2022.3196459
3. **Lange, B., Li, J., & Kochenderfer, M. J. (2024).** *Scene Informer: Anchor-based Occlusion Inference and Trajectory Prediction in Partially Observable Environments.* IEEE ICRA 2024. https://arxiv.org/abs/2309.13893
4. **Yuan, Y., Weng, X., Ou, Y., & Kitani, K. M. (2021).** *AgentFormer: Agent-Aware Transformers for Socio-Temporal Multi-Agent Forecasting.* ICCV 2021, pp. 9813–9823. https://arxiv.org/abs/2103.14023
5. **Vemula, A., Muelling, K., & Oh, J. (2018).** *Social Attention: Modeling Attention in Human Crowds.* IEEE ICRA 2018, pp. 4601–4607. https://arxiv.org/abs/1710.04689
6. **Liao, H., Wang, C., Li, Z., Li, Y., Wang, B., Li, G., & Xu, C. (2024).** *Physics-Informed Trajectory Prediction for Autonomous Driving under Missing Observation.* IJCAI-24, pp. 6841–6849. https://ijcai.org/proceedings/2024/756
7. **Nayakanti, N., Al-Rfou, R., Zhou, A., Goel, K., Refaat, K. S., & Sapp, B. (2022).** *Wayformer: Motion Forecasting via Simple and Efficient Attention Networks.* arXiv:2207.05844. https://arxiv.org/abs/2207.05844
8. **Waymo (2026).** *About the Waymo Open Dataset.* https://waymo.com/open/about/
9. **Waymo Research (2026).** *Waymo Open Dataset Scenario Protobuf Schema (`scenario.proto`).* https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/scenario.proto
10. **Waymo Research (2026).** *Waymo Open Dataset Map Protobuf Schema (`map.proto`).* https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/protos/map.proto
11. **Bai, S., Kolter, J. Z., & Koltun, V. (2018).** *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.* arXiv:1803.01271. https://arxiv.org/abs/1803.01271
12. **Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018).** *Graph Attention Networks.* ICLR 2018. https://arxiv.org/abs/1710.10903
13. **Jaegle, A., Gimeno, F., Brock, A., Vinyals, O., Zisserman, A., & Carreira, J. (2021).** *Perceiver: General Perception with Iterative Attention.* ICML 2021 (PMLR 139), pp. 4651–4664. https://proceedings.mlr.press/v139/jaegle21a.html
14. **Sohn, K., Yan, X., & Lee, H. (2015).** *Learning Structured Output Representation using Deep Conditional Generative Models.* NeurIPS 2015, Vol. 28. https://papers.nips.cc/paper/2015/file/8d55a249e6baa5c06772297520da2051-Paper.pdf
15. **Ho, J., Jain, A., & Abbeel, P. (2020).** *Denoising Diffusion Probabilistic Models.* NeurIPS 2020, Vol. 33. https://arxiv.org/abs/2006.11239
16. **Song, J., Meng, C., & Ermon, S. (2021).** *Denoising Diffusion Implicit Models.* ICLR 2021. https://arxiv.org/abs/2010.02502
17. **Nichol, A. Q., & Dhariwal, P. (2021).** *Improved Denoising Diffusion Probabilistic Models.* ICML 2021 (PMLR 139), pp. 8162–8171. https://proceedings.mlr.press/v139/nichol21a.html
