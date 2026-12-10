1. **Original Paper Baseline Reproduction & Bug Fixes (`original_pipeline` & `openset_pipeline`)**
   * Reproduced the original Siamese CNN baseline over 8-bit RGB amplitude heatmaps, uncovering critical evaluation flaws: closed-set data leakage (all 81 identities present in both train and test), an identity-parsing bug grouping distinct subjects together, omitted Rank-1 hits in mAP, and missing L2 embedding normalization.
   * Enforced a strict **40-train / 41-test open-set identity split**, fixed ID parsing and mAP calculation, and added L2 normalization (`openset_pipeline` `v2`: **70.7% Rank-1**, **55.1% mAP** with classification loss).

2. **Transition to Metric Learning on RGB Heatmaps (`openset_tripletloss_pipeline`)**
   * Replaced classification losses (`CrossEntropy` + `CosineEmbeddingLoss`) with **Hard Triplet Loss** and a balanced `PKSampler` ($P=8, K=4$).
   * Evaluated the baseline Siamese CNN (`v1`, 20 epochs: **47.8% Rank-1**, **29.9% mAP**) and an upgraded 4-block Siamese CNN (`v3`, 100 epochs: **57.56% Rank-1**, **48.10% mAP** on 100-packet windows; **59.97% Rank-1**, **49.44% mAP** on 200-packet windows).

3. **Naive & Gated Phase Integration on RGB Heatmaps (`openset_tripletloss_pipeline_w_phase`)**
   * Extended RGB heatmaps to 6 channels (3 RGB Amplitude + 3 RGB Phase) using a Light-Gated Two-Stream CNN to fuse phase heatmaps with amplitude heatmaps.
   * Performance remained bottlenecked by image rendering (**58.29% Rank-1**, **45.49% mAP** at 100 packets; **59.40% Rank-1**, **41.92% mAP** at 200 packets).

4. **Bypassing Image Rendering: Raw `float32` Tensors on 2D CNNs (`openset_raw_tripletloss_pipeline` & `_w_phase`)**
   * Eliminated PNG rendering, colormap quantization, per-window Min-Max auto-scaling, and resizing by feeding raw `float32` tensors (`[1, 100, 52]` and `[2, 100, 52]`) directly into the Upgraded Siamese CNN.
   * **Amplitude-only jump:** Rank-1 surged by **+26.59%** to **84.15%** (**72.57% mAP**) at 100 packets (**79.48% Rank-1**, **69.29% mAP** at 200 packets).
   * **Raw Phase impact on 2D CNNs:** Concatenating raw phase penalized the 2D CNN at 100 packets (**78.29% Rank-1**, **62.98% mAP**, `-5.86%`), while providing a modest gain at 200 packets (**80.92% Rank-1**, **72.97% mAP**, `+1.44%`).

5. **Native Graph Representation & Graph Attention Network (`graph_representation_pipeline`, Amp-Only)**
   * Modeled the 52 OFDM subcarriers as nodes in a fully connected graph (2,704 edges) with learnable subcarrier positional embeddings, per-node 1D temporal convolutions, two `GATConv` layers, multi-faceted readout (`mean + max` pooling), and **Graph Consistency Triplet Loss** (Triplet Loss + L2 attention regularization).
   * Conducted systematic architectural ablations (`v1`–`v9`: multi-head attention, loss/LR tuning, temporal resolution, multi-scale 1D CNNs), establishing an amplitude-only ceiling of **83.40% Rank-1** (**70.30% mAP**) at 100 packets (`v5`) and **82.93% Rank-1** (**69.66% mAP**) at 200 packets (`v10_200p`).

6. **Multi-Channel GNN with Raw Phase & Extended 200-Packet Windows (`graph_representation_pipeline_w_phase`)**
   * Stacked synchronized IQR-sanitized amplitude and raw phase as 2-channel node inputs (`[52, 2, T]`). Unlike the 2D CNN, the GNN benefited immediately from raw phase at 100 packets (**84.88% Rank-1**, **71.14% mAP**, `+1.48%`).
   * Expanded the temporal window from 100 to **200 packets** (`stride=50`) to capture full macro-gait cycles, boosting the raw-phase GNN to **85.80% Rank-1** (**74.20% mAP**, `+2.87%` over amplitude-only).

7. **Subcarrier Self-Attention on Raw CNNs (`CNN + Attention`)**
   * Added a Multi-Head Self-Attention block across the subcarrier dimension of the raw 2D CNN (`benchmark_attn.ipynb`, `benchmark_attn_200pks.ipynb`) to isolate whether GNN gains stemmed solely from attention or from explicit 52-node graph topology.
   * At 100 packets, `CNN + Attention` reached **82.20% Rank-1** (Amp) and **78.54%** (Amp + Raw Phase); at 200 packets, it improved to **83.36% Rank-1** (Amp) and **84.65% Rank-1** (**73.55% mAP**, Amp + Raw Phase), confirming that attention helps on longer windows while the explicit graph representation still retains an edge.

8. **Two-Stream GNN Architecture (`benchmark_2stream.ipynb`, 200 Packets)**
   * Split the 1D temporal convolution encoder into two separate branches for amplitude and raw phase prior to node-level fusion.
   * Achieved much faster early convergence (**59.68% Rank-1** at epoch 1 vs. `40.89%` for single-stream), but plateaued at **83.36% Rank-1** (**70.87% mAP**), underperforming joint temporal extraction (`85.80%`) on raw phase.

9. **Linear Phase Sanitization Ablation: Global IQR vs. Local Hampel Filtering**
   * Applied on-the-fly phase unwrapping across the 52 subcarriers and per-packet linear CFO/SFO detrending, comparing global **IQR clipping** against a local sliding-window **Hampel filter** (`window=7`, `sigma=3.0`):
     * **100-packet GNN:** Accelerated early convergence, settling at **83.17% Rank-1** (**70.06% mAP**) with IQR and **82.20% Rank-1** (**70.53% mAP**) with Hampel.
     * **200-packet GNN:** Global IQR reached **84.36% Rank-1** (**77.79% mAP**), while **local Hampel filtering achieved the highest Rank-1 peak of the study at 86.37%** (**76.90% mAP**).
   * *(Control check)* Also tested temporal IQR/Hampel filtering on amplitude-only graphs (`81.95%` / `80.00%` at 100-pkt; `79.77%` / `83.07%` at 200-pkt), confirming that raw amplitude is already stable and phase sanitization is the primary driver.

10. **Cross-Environment / Cross-Pose Exploration (`Prometheus Lab / ReID44`) & Static-Ceiling Discovery**
    * Evaluated the GNN pipeline on the Prometheus Lab dataset (`ReID44`: `saluto` vs. `tPose`), observing a drop to ~35%–40% Rank-1 under strictly cross-pose splits and a reversal where amplitude-only outperforms raw phase.
    * A deterministic temporal-mean baseline revealed that WiPER's consecutive A/B recordings (~24s apart) create a static multipath ceiling (~84%–87%), motivating the current transition to **ReID44 (`cross_pose`)** with **phase-sanitized CNN/GNN models**, **Two-Stream architectures**, and **Subcarrier-Level Gated Fusion**.