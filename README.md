# SegMaST — Mamba-based Spatio-Temporal Modeling for Longitudinal Segmentation

<p align="center">
  <!-- Replace with your actual file path in the repo -->
  <img src="assets/segmast_overview.png" alt="SegMaST overview" width="900"/>
</p>

SegMaST is a **Mamba-based spatio-temporal** framework for **longitudinal medical image segmentation**.  
It jointly predicts:
- a **baseline (whole) mask** at the first timepoint, and
- a **progression/new-region mask** at follow-up timepoints,

while explicitly addressing the real-world imbalance where **most follow-up scans show no progression**.

**Paper (OpenReview PDF):**
- https://openreview.net/pdf?id=aJU5lkPRao

---

## What’s in the paper (quick summary)

### Key idea
Longitudinal segmentation is often done by processing timepoints independently (or by simple concatenation), which can cause **longitudinal inconsistency** and poor sensitivity to subtle change. SegMaST instead models time explicitly and efficiently via **state-space (Mamba) blocks**.

### Architecture (high level)
- **2.5D training + multi-view 3D inference**  
  Train on 2D slices, and at inference aggregate probability maps from **axial/coronal/sagittal** views into a single 3D prediction.
- **Hierarchical encoder** with repeated **Spatio-Temporal (ST) blocks**
  - Core component: **MaST (Mamba Spatio-Temporal) module**
  - Reshapes features into **temporal-first** and **spatial-first** sequences and processes them with a **Mamba selective state-space model** (linear complexity).
- **Lightweight decoder** (CNN/MLP-style) with **dual heads**
  - **Baseline head**: whole baseline mask
  - **Progression head**: new/progressive regions at follow-up
- **Imbalance-aware loss accumulation**
  - Prevents gradients from being dominated by the many **empty progression masks** in no-progression follow-ups by selectively filtering/sampling those losses.

### Datasets & evaluation (as described in the paper)
- Longitudinal **MS** cohorts (in-house + **MSSEG-2**)
- Longitudinal **diffuse glioma** cohort (**UCSF-ALTPD**)
- Metrics reported include **Dice** and **lesion-wise F1** (plus PPV / disease-activity assessment where applicable).
