## Research Objective and Hypotheses

Study and compare the geometry of the representation space (*representation landscape*) in small generative models (100M–350M parameters) belonging to different paradigms, adopting the density-based analysis tools introduced by Doimo et al.

The central hypothesis is to verify whether, moving from a **pure Masked Diffusion Model (Full DM)** to a **pure Autoregressive model (Full AR)** through **hybrid (*position-dependent*) DMs**, a continuous transition emerges in layer geometry and cluster organization as the input context varies.

---

## Dataset and Formatting (`kaist-ai/CoT-Collection`)

A controlled and balanced subset is constructed from **`kaist-ai/CoT-Collection`**, leveraging its native two-level label structure:

* **Structure of each example:**
* *Input (`source`):* question / task prompt.
* *Output (`rationale` + `target`):* `{short explanation} [RESULT] {concise answer}`.

* **Filtering criteria:**
* Selection of **10–20 heterogeneous tasks/categories** (equivalent to MMLU subjects) with a **discrete concise answer** (e.g., `Yes`/`No` or `A`/`B`/`C`/`D`) to ensure a clean signal on small models.
* Length filtering: discard explanations that are too long (for compatibility with BERT-style models and inference costs) or too short (e.g., $< 6$ tokens, to allow progressive prefix sampling).
* Addition of **`[RESULT]` as a single special token** to the vocabularies of all models, to make its recognition unambiguous.

* **Split:**
* *Train set:* ~50,000–100,000 examples to allow small models to learn both the reasoning structure and answer prediction.
* *Test set:* **8,000–10,000 examples balanced across tasks** (comparable in scale to the 9,181 examples in Doimo et al.), required for reliable density estimation in the latent space.

* **Reference labels for the analysis:**
* *Semantic partition:* the `task` to which the question belongs.
* *Decision partition:* the class of the final `concise answer`.

---

## Experimental Protocol (Progressive Prefix Inference and Extraction)

On the test set (where both the prompt and the ground-truth answer are known), each model is evaluated by gradually increasing the fraction of the ground-truth answer provided as a prefix:

* **Normalized prefix steps:** For each test set entry, **5 passes** are performed corresponding to percentage fractions of the ground-truth prefix (e.g., $f \in \{0\%, 25\%, 50\%, 75\%, 100\%\}$ of the `rationale` length), so as to align sequences of different lengths and keep computational costs low:
* At $f = 0\%$, the model receives only the `prompt` and freely generates the entire sequence.
* At intermediate steps, it receives `prompt + ground_truth[:f]` and freely generates the rest according to its paradigm (causal decoding for AR, *demasking schedule* for DMs).
* At $f = 100\%$, the model receives the entire ground-truth explanation up to and including `[RESULT]`, leaving only the final answer to be determined.

* **Dynamic anchoring on `[RESULT]` and embedding extraction:**
* Once text generation finishes, the **`[RESULT]` marker is located wherever it appears in the generated sequence** (removing the fixed-position $n$ constraint and avoiding the risk of premature `<EOS>`).
* The activation vector (*hidden state*) of **each layer** is extracted at the embedding of the **token immediately following `[RESULT]`** (the position of the concise answer).
* *Fallback handling:* For any sequences in which a model omits `[RESULT]`, the failure rate is recorded as a diagnostic metric (and the case is handled either by appending `[RESULT]` at the end of the sequence or by consistently filtering the valid subset).

* **Behavioral control metrics:** For each model and each level $f$, the accuracy on the answer after `[RESULT]` and the percentage of syntactically valid sequences are recorded, so that geometric differences can also be interpreted with respect to prediction quality.

---

## 5. Geometric Analysis Pipeline (DADApy)

For each *(model, prefix level $f$, layer $l$)* combination, a point cloud of size $N_{\text{test}} \times d$ is obtained and analyzed directly in the high-dimensional space without dimensionality reduction:

* **Intrinsic Dimension (ID):** Estimated via the **Gride** algorithm ($k = 16$ neighbors), to identify expansion/compression peaks and the two-phase transition across layers.
* **Clustering and Density (ADP):** Application of **Advanced Density Peaks** ($k = 16$, confidence $Z = 1.6$) to measure the **number of clusters (density peaks)** and the **fraction of *core points*** relative to peripheral (*halo*) points.
* **Semantic and decision alignment (ARI):** Computation of the **Adjusted Rand Index** between the clusters discovered by ADP and:
* the prompt **tasks/categories** ($\text{ARI}_{\text{task}}$), to verify where semantic structure emerges;
* the final **concise answers** ($\text{ARI}_{\text{answer}}$), to verify where the decision nucleates.

* **Neighborhood Overlap:** Measure of the fraction of shared $k$-neighbors between different point clouds, used along two axes:
* *Cross-model (at fixed $f$):* geometric distance between Full DM, *position-dependent* DM, and Full AR.
* *Intra-model (as $f$ varies):* how quickly the geometry at $0\%, 25\%, 50\%, 75\%$ converges toward the final state at $100\%$.

---

## 6. Main Plots to Produce

1. **Layer profiles (comparison across the 4 models at fixed $f$, e.g., $f = 0\%$ and $f = 100\%$):** overlaid curves of ID, number of clusters, *core point fraction*, $\text{ARI}_{\text{task}}$, and $\text{ARI}_{\text{answer}}$ to observe the `Full DM` $\leftrightarrow$ `Hybrid DM` $\leftrightarrow$ `Full AR` spectrum.
2. **Prefix evolution (per single model):** 5 overlaid curves ($f = 0\%, 25\%, 50\%, 75\%, 100\%$) across layers to observe how increasing the ground-truth context anticipates or alters the geometric transition.
3. **Neighborhood Overlap Matrix/Curves across the 4 models:** direct quantitative verification of the progressive convergence of *position-dependent* DMs toward AR geometry as $f$ increases and along network depth.

---

## 7. Implementation Notes to Keep Costs Low

* **Compact storage:** save point clouds in `float16` (4 models $\times$ 5 levels of $f$ $\times$ 12–24 layers $\approx$ 3–9 GB total on disk).
* **DADApy acceleration:** precompute the matrix of the top $k_{\max}$ neighbors (e.g., $k_{\max} = 100$) on GPU with PyTorch (`torch.cdist` + `topk`) and pass it directly to DADApy, reducing the entire geometric analysis from hours to a few minutes.
