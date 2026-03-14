# Residual Stream Geometry in Transformers

A mechanistic study of how hidden state dimensionality, representational geometry,
and training dynamics change across model widths (d=128, 256, 512) in a GPT-style
transformer trained on WikiText-2.

**Original hypothesis:** Effective rank of hidden states decreases with depth
(later layers compress representations into fewer dimensions), justifying
layer-wise dimensionality reduction for efficient transformers.

**What the data showed:** The hypothesis was wrong in an interesting way.
Effective rank *increases* with depth and with training. But the investigation
surfaced several unexpected findings about capacity utilisation, training
dynamics, and layer-wise computation that are more useful than the original
question.

---

## Model & Setup

| Config | d=128 | d=256 | d=512 |
|--------|-------|-------|-------|
| d_model | 128 | 256 | 512 |
| d_ff | 512 | 1024 | 1024 |
| n_layers | 6 | 6 | 6 |
| n_heads | 2 | 4 | 4 |
| Parameters | ~4M | ~15M | ~57M |
| Dataset | WikiText-2 | WikiText-2 | WikiText-2 |
| Training steps | 16 000 | 16 000 | 8 000 |

Metrics measured every 100 steps on a held-out validation batch:
effective rank (Roy & Vetterli), stable rank, participation ratio,
TWO-NN intrinsic dimensionality, token cosine similarity, linear CKA,
and residual contribution ratio ‖Δ‖/‖x+Δ‖.

---

## Findings

### 1. Capacity utilisation converges to ~79% regardless of width

![Utilisation ratio at L3 during training](plots/utilisation_ratio_dynamics_midlayer.png)

`eff_rank / d_model` at the middle layer (L3) converges to approximately **79%
for all three model widths** by the end of training. The curves are nearly
on top of each other from step ~8 000 onwards.

The task, not the model width, sets the ceiling on how much of the residual stream gets used. d=512 allocates 512 dimensions
but the training signal only justifies using ~400 of them. d=128 allocates 128
and uses ~100. The surplus in d=512 is genuine waste, not reserve capacity.


### 2. Wider models use their extra capacity inefficiently at later layers

![Utilisation ratio final](plots/utilisation_ratio_final.png)

At the final checkpoint, the utilisation ratio across layers forms a
**consistent U-shape for all three widths**: ~80% at Emb, dips to ~73–74% at
L1–L2, then rises to ~82–87% at L5–L6.

Critically, d=512 has the **lowest utilisation at every layer from L3 onwards**
(~82–83% at L6 vs ~87% for d=256 and ~84% for d=128). Wider models proportionally
leave more of their capacity unused in the layers that do the most refinement.
d=128 and d=256 are more tightly packed throughout.


### 3. d=128 generalises better than d=256 despite being 2× smaller

![Validation loss](plots/loss_val.png)

- d=128 converges to val loss **~5.40**
- d=256 converges to val loss **~5.80**
- d=512 **overfits** — val loss rises sharply after step ~2 000 and never recovers

This result directly contradicts the assumption that more parameters always helps.
d=128 achieves lower validation loss with 4× fewer parameters than d=256. The
model with the highest capacity utilisation generalises best; the model with the
most slack overfits fastest.


### 4. The early rank collapse is width-dependent

![Rank dynamics d=128](plots/rank_dynamics_128.png)
![Rank dynamics d=512](plots/rank_dynamics_512.png)

In d=128 and d=256, effective rank in all transformer layers **collapses sharply
around step 200–500** then recovers monotonically. The collapse depth is largest
at L2, not L6 (deeper layers collapse further, which is counterintuitive).
The embedding layer does not collapse — it starts high, dips gently, then recovers.

In d=512, **no early collapse is visible** — rank rises monotonically from the
first measurement. This is a qualitative difference, not just a scaling of the
same pattern. A possible explanation: d=512 has enough parameter redundancy
that gradient updates never force a low-rank bottleneck. d=128 and d=256 are
tight enough that the optimizer temporarily concentrates information into fewer
directions before expanding again.


### 5. Layer 1 is doing all the work — layers 2–6 are refinements

![CKA consecutive layers](plots/inter_cka_final.png)
![Cosine sim consecutive layers](plots/inter_cosine_sim_final.png)

Two metrics tell the same story:

- **CKA at L0→L1**: ~0.55 for all widths (representations change substantially)
- **CKA at L1→L2 onwards**: 0.91–0.97 (representations barely change)

- **Cosine sim at L0→L1**: d=128: 0.65 / d=256: 0.37 / d=512: 0.18
- **Cosine sim at L1→L2 onwards**: all converge to 0.90–0.94

L1 is the only layer that qualitatively transforms the residual stream. Every
subsequent layer makes small incremental adjustments to what L1 established.
This is consistent with findings in larger pretrained models where early layers
are disproportionately important for representation formation.

The cosine sim result also shows that **wider models transform L1 more
dramatically** — d=512's output of L1 is nearly orthogonal to its input (cos-sim
0.18), while d=128's is still relatively aligned (0.65).


### 6. Wider models do more work at L1 but achieve the same representational change

![Residual contribution ratio](plots/inter_residual_ratio_final.png)

At L0→L1, the residual contribution ratio (how much the block output dominates
over the passthrough):
- d=512: **~0.99** (block output ≈ entire representation)
- d=256: **~0.95**
- d=128: **~0.80**

From L1→L2 onwards, all three converge to **~0.33–0.45** and stay there.

Combined with the CKA result: d=512 expends nearly all its "force" at L1 and
achieves a similar functional representational change (CKA ~0.55) as d=128,
which expends only 80%. Narrower models are more efficient at L1: less work
for the same CKA outcome. From L2 onwards, width has no effect on how much
work each layer does.

### 7. The residual stream expands intrinsic dimensionality across layers

![TWO-NN intrinsic dimensionality](plots/twonn_final.png)

TWO-NN intrinsic dimensionality increases monotonically from Emb to L6 for all
widths:
- d=128: **~2 → ~8**
- d=256: **~2 → ~11.5**
- d=512: **~3 → ~13.7**

All are far below their ambient dimensions (128 / 256 / 512). The task requires
at most ~14 intrinsic dimensions regardless of how wide the model is.

There is also a **small dip at L2** for d=512 and d=256 — the intrinsic
dimensionality briefly drops before continuing to rise. This mirrors the
utilisation U-shape and is consistent with L1 performing a large transformation
that L2 then partially consolidates.


### 8. Narrower models have more concentrated spectral structure

![Variance explained top-4](plots/var_explained_top4_final.png)
![Variance explained top-32](plots/var_explained_top32_final.png)

The top-4 singular vectors explain:
- d=128: **23–35%** of variance across layers
- d=256: **17–27%**
- d=512: **12–21%**

The top-32 explain:
- d=128: **67–77%**
- d=256: **47–63%**
- d=512: **42–50%**

Narrower models concentrate their information into fewer dominant directions.
This is forced spectral efficiency: with only 128 dimensions, the optimizer
packs structure into the top singular vectors. d=512 spreads the same
information more diffusely across more directions. The fact that d=128
generalises better suggests that this forced concentration is regularising,
not lossy.

### 9. Token cosine similarity is consistently higher in narrower models

![Token cosine similarity](plots/token_cosine_sim_final.png)

Mean pairwise cosine similarity between token representations within each layer:
- d=128: **~0.08–0.10** throughout
- d=256: **~0.05–0.10**, dropping toward later layers
- d=512: **~0.04–0.08**, lowest overall

Narrower models have more similar token representations — a form of
representational compression at the token level. Importantly, this does not
hurt generalisation (d=128 has the best val loss). It suggests that some
amount of shared structure across tokens is not a failure mode; it may even
be part of why d=128 overfits less.

All three models show a **dip at L1 then bump at L2** — another signature of
L1's large transformation followed by L2's partial consolidation.

---

## Summary of Main Results

| Finding | Evidence |
|---------|----------|
| Task determines capacity utilisation (~79%), not model width | Utilisation ratio dynamics |
| d=512 overfits; d=128 generalises better than d=256 | Validation loss curves |
| Early rank collapse occurs in d=128/256 but not d=512 | Rank dynamics per model |
| L1 is the only layer doing substantial transformation | CKA + cosine sim at L0→L1 |
| Wider models do more work at L1 for the same outcome | Residual ratio + CKA joint reading |
| Representations live on a ~8–14 dim manifold regardless of width | TWO-NN intrinsic dim |
| Narrower models have more concentrated spectral structure | Variance explained top-k |
| Utilisation U-shape (compress then expand) is width-invariant | Utilisation ratio final |

## Practical Implication

For this task and scale, **d=128 is the right model**. It uses ~84% of its
capacity, generalises best, and requires 4× fewer parameters than d=256.
d=512 is over-provisioned — it spends extra parameters on L1 transformation
and later-layer slack that the task does not justify.

A natural follow-up question (not answered here) is: what happens at d=64?
The TWO-NN data suggests the task needs ~8 intrinsic dimensions; d=64 with
~74% utilisation would be approaching the floor. That experiment would
locate the true capacity threshold.

## Repository Structure

```
├── data_redundancy.py       
├── plot_from_json.py        
├── plot_comparison.py       
├── Rank128/
│   ├── rank_results.json
│   ├── loss_log.json
│   └── *.png
├── Rank256/
│   ├── rank_results.json
│   ├── loss_log.json
│   └── *.png
├── Rank512/
│   ├── rank_results.json
│   ├── loss_log.json
│   └── *.png
└── plots/
    └── *.png
```