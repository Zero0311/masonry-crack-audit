# Masonry Crack Detection: How Much Data, How Diverse, and Does It Generalise?

An audit of image-based crack detection on masonry walls with CNNs. It asks the questions that decide
whether such a model is useful for **seismic damage assessment**: does ImageNet transfer learning help,
how does performance scale with the **size** and **diversity** of the labelled data, which class is the
bottleneck, what happens on **wall appearances the model has never seen**, and can the model be **compressed for
edge deployment** (drone, phone, embedded board)?

<p align="center"><img src="fig_results.png" width="100%"></p>

## Results at a glance

All numbers are mean ± std over **3 seeds**. They are measured on held-out tiles with the natural class
imbalance (2.6% cracks), using an ImageNet-pretrained ResNet-18 unless stated.

| Finding | Evidence |
|---|---|
| **Transfer learning matters most at full scale** | Fine-tuned macro-F1 **0.855 ± 0.019** vs. **0.750 ± 0.004** from scratch and **0.699** for a linear probe; average precision 0.756 vs. 0.514 |
| **Small labelled sets give high recall but many false alarms** | With 25–400 tiles per class, crack recall is 0.90–0.96 but precision only 0.18–0.25 (macro-F1 0.61–0.68) |
| **Both classes have to grow** (2×2 study, E5) | Many no-crack tiles with only 100 cracks: precision 0.86, recall **0.18**. Many cracks with only 400 no-crack tiles: recall 0.97, precision **0.24**. Only all + all gives balanced performance (0.73 recall / 0.71 precision) |
| **Accuracy drops on unseen wall appearance** (E4) | Macro-F1 falls from **0.854 → 0.752** when whole appearance clusters are held out; average precision falls 0.74 → 0.45. Training from scratch drops further (0.750 → 0.661) |
| **Diversity at a tiny budget did not measurably help** (E3) | With 120 labelled tiles, drawing them from 3 vs. 30 appearance clusters gave 0.63 ± 0.17 vs. 0.65 ± 0.02. The mean barely moves, but variance shrinks sharply with more clusters |
| **INT8 quantization is nearly free; pruning is not** (E6) | Post-training INT8 makes the model **4× smaller** (44.8 → 11.3 MB) and **3.3× faster** on one CPU thread (23.7 → 7.3 ms per tile) with macro-F1 0.854 vs. 0.855. Structured pruning cuts parameters 2–11× but costs 4–18 points of macro-F1 after a short fine-tune |
| **Errors are interpretable** | Grad-CAM shows false alarms on stains, discolouration and shadows, and misses on thin or low-contrast cracks |

## Data and cleaning

**Dataset.** [*Dataset for Crack Detection in Images of Bricks and Masonry Using CNNs*](https://zenodo.org/records/6870108)
(Zenodo 6870108, CC BY 4.0). It contains 227 × 227 px tiles cut from drone photos of brick buildings in
Hamburg (Speicherstadt and Kesselhaus), labelled *crack* or *no crack*.

**Cleaning, done before any split:**
- **Duplicates removed.** Hashing every file found **2,024 exact duplicates**: one block of no-crack tiles
  appears twice under different file numbers. All were removed so that no image can sit in both train and
  test. No identical image carried both labels.
- **What remains:** **37,931 unique tiles, 994 of them cracks (2.6%).**
- **Appearance clusters.** No photo or building IDs are provided, so tiles were grouped by visual
  appearance: frozen ImageNet ResNet-18 features clustered by k-means into **30 appearance clusters**
  (brick type, lighting, zoom, surface condition). The clusters drive the diversity and generalisation
  experiments.

## Experiments

| | Question | Design |
|---|---|---|
| **E1** | Does ImageNet pretraining help? | Fine-tuning vs. linear probe (frozen backbone) vs. training from scratch |
| **E2** | How does performance scale with data? | 25, 100 or 400 tiles per class, or all (696 cracks + 25,855 no-crack) |
| **E3** | Does diversity matter at a fixed budget? | 60 + 60 tiles drawn from 3, 6, 12 or 30 appearance clusters |
| **E4** | Does it generalise to unseen appearance? | About 20% of tiles held out as **whole clusters**; train on the rest, test on seen vs. unseen clusters |
| **E5** | Which class is the bottleneck? | 2 × 2 design: cracks ∈ {100, all} × no-crack ∈ {400, all} |
| **E6** | Can it run on an edge device? | FP16, INT8 post-training quantization, structured channel pruning (30/50/70%) and pruning + INT8; size, parameters and single-thread CPU latency |

**Training:**
- **Model and resolution:** ResNet-18 at 128 px, with the uint8 dataset held on the GPU.
- **Augmentation, on the GPU:** flips, 90° rotations (cracks have no preferred direction), and brightness and contrast jitter.
- **Batches:** class-balanced, half crack and half no-crack.
- **Optimiser:** AdamW with a one-cycle schedule, mixed precision (AMP) and label smoothing 0.05.

**Evaluation:**
- **Metrics:** macro-F1 as the headline metric, plus crack recall, crack precision, ROC-AUC and average precision (PR-AUC).
- **Split:** a stratified 70 / 10 / 20 train / val / test split.

## Detailed results

### E1 + E2: transfer learning × training-set size

| Model | Tiles per class | Macro-F1 | Crack recall | Crack precision | Avg. precision |
|---|---|---|---|---|---|
| Pretrained | 25 | 0.613 ± 0.065 | 0.903 | 0.181 | 0.320 |
| Scratch | 25 | 0.579 ± 0.076 | 0.831 | 0.149 | 0.220 |
| Pretrained | 100 | 0.670 ± 0.023 | 0.918 | 0.242 | 0.422 |
| Linear probe | 100 | 0.663 ± 0.018 | 0.881 | 0.234 | 0.370 |
| Scratch | 100 | 0.619 ± 0.010 | 0.903 | 0.179 | 0.248 |
| Pretrained | 400 | 0.679 ± 0.016 | 0.963 | 0.252 | 0.443 |
| Scratch | 400 | 0.645 ± 0.018 | 0.948 | 0.208 | 0.332 |
| **Pretrained** | **all** | **0.855 ± 0.019** | 0.730 | **0.708** | **0.756** |
| Scratch | all | 0.750 ± 0.004 | 0.864 | 0.374 | 0.514 |
| Linear probe | all | 0.699 ± 0.002 | 0.915 | 0.283 | 0.552 |

Pretraining wins at every size. The jump from 400 per class to "all" comes mostly from the 25,855 no-crack
tiles, which teach the model what harmless mortar joints and edges look like. E5 tests this directly.

### E3: diversity at a fixed budget (120 tiles)

| Clusters sampled | 3 | 6 | 12 | 30 |
|---|---|---|---|---|
| Macro-F1 | 0.626 ± 0.174 | 0.577 ± 0.075 | 0.639 ± 0.051 | 0.653 ± 0.015 |

There is no clear gain in the mean at this budget. The spread across seeds, however, shrinks about
tenfold from 3 to 30 clusters, so diverse sampling makes results far more predictable.

### E4: seen vs. unseen appearance clusters

| Model | Seen clusters, macro-F1 | Unseen clusters, macro-F1 | Seen AP | Unseen AP |
|---|---|---|---|---|
| Pretrained | 0.854 ± 0.010 | **0.752 ± 0.044** | 0.741 | 0.448 |
| Scratch | 0.750 ± 0.015 | 0.661 ± 0.074 | 0.541 | 0.238 |

### E5: more cracks or more background?

| Cracks | No-crack | Macro-F1 | Crack recall | Crack precision |
|---|---|---|---|---|
| 100 | 400 | 0.747 ± 0.004 | 0.836 | 0.373 |
| 100 | 25,855 | 0.640 ± 0.001 | **0.176** | 0.861 |
| 696 | 400 | 0.672 ± 0.013 | 0.973 | **0.241** |
| 696 | 25,855 | **0.855 ± 0.019** | 0.730 | 0.708 |

The scarce class decides which kind of error dominates. With few cracks the model misses most of them;
with few no-crack examples it raises false alarms. The 696 + 25,855 cell reproduces the E1 result exactly
for every seed, which confirms that the pipeline is deterministic.

### E6: compression for edge deployment

<p align="center"><img src="fig_compression.png" width="100%"></p>

The full-data pretrained model (identical to E1, 3 seeds) was compressed after training. Latency is the
median of 200 single-tile (128 px) forward passes on **one CPU thread**, as a proxy for an embedded device.

| Variant | Params (M) | Size (MB) | CPU latency (ms) | Speed-up | Macro-F1 | Crack recall | Crack precision | Avg. precision |
|---|---|---|---|---|---|---|---|---|
| FP32 (baseline) | 11.18 | 44.8 | 23.7 | 1.0× | 0.855 ± 0.019 | 0.730 | 0.708 | 0.756 |
| FP16 | 11.18 | 22.4 | — | — | 0.855 ± 0.019 | 0.730 | 0.708 | 0.756 |
| **INT8 (post-training)** | 11.18 | **11.3** | **7.3** | **3.3×** | **0.854 ± 0.016** | 0.727 | 0.708 | 0.755 |
| Pruned 30% | 5.46 | 21.9 | 15.4 | 1.5× | 0.811 ± 0.004 | 0.839 | 0.512 | 0.660 |
| Pruned 50% | 2.80 | 11.3 | 10.0 | 2.4× | 0.742 ± 0.002 | 0.896 | 0.355 | 0.546 |
| Pruned 70% | 1.00 | 4.0 | 5.9 | 4.0× | 0.674 ± 0.012 | 0.921 | 0.246 | 0.394 |
| Pruned 50% + INT8 | 2.80 | **2.9** | **4.6** | **5.2×** | 0.738 ± 0.003 | 0.901 | 0.347 | 0.555 |

- **Quantization:** INT8 is the clear winner. It is 4× smaller and 3.3× faster with no measurable loss
  (calibrated on just 512 training tiles).
- **Pruning:** removing channels shrinks the network much more but turns the detector trigger-happy. Recall
  rises while precision falls, so false alarms grow. ROC-AUC stays at 0.96–0.97, so the pruned models still
  separate most tiles; the loss is concentrated in the top-ranked predictions (average precision falls).
  These pruned models had only 600 fine-tuning steps; longer fine-tuning, distillation from the full model
  and threshold tuning are the obvious next steps.
- **Combined:** pruning 50% plus INT8 gives a 2.9 MB model at 4.6 ms per tile, the most efficient option
  when some accuracy can be traded away.

### Error analysis (Grad-CAM, seed 0, full data)

<p align="center"><img src="fig_gradcam.png" width="80%"></p>

On the held-out test set: 156 cracks detected, 43 missed, 61 false alarms, 7,327 correct no-crack tiles.
False alarms concentrate on stains, colour changes and shadows; misses are thin or low-contrast cracks.

## Limitations

- **Binary labels only.** The dataset marks crack vs. no crack, not damage *levels* such as crushing or
  separation, so this is a first stage of damage classification.
- **Possible tile leakage.** Tiles from the same drone photo can fall on both sides of the random split,
  because no photo IDs exist. E4's cluster hold-out is the safeguard and gives the more realistic estimate.
- **Fixed decision threshold.** All metrics use a 0.5 threshold after class-balanced training. Tuning the
  threshold on the validation split would trade recall against precision; average precision is reported
  because it does not depend on the threshold.
- **One building set.** All images come from two buildings in Hamburg, so testing on other masonry
  datasets is the natural next step.

## Reproduce

Open `masonry_crack_audit.ipynb` in Google Colab with a GPU runtime and choose **Run all**. It downloads the
dataset (382 MB, MD5-checked) and writes all results and figures. The main run (E1–E4 and Grad-CAM) took
**25 minutes on an NVIDIA L4**. `e5_cracks_vs_background.ipynb` (E5) and `compression_benchmark.ipynb` (E6) reuse the same pipeline.

```
masonry_crack_audit.ipynb        E1–E4 + Grad-CAM, executed with outputs
e5_cracks_vs_background.ipynb    E5, executed with outputs
compression_benchmark.ipynb      E6, executed with outputs
results_compression.json         E6 runs (per seed and variant)
results.json                     every run: config, seed, all metrics
results_balance.json             E5 runs
results_raw.json                 per-run log written during training
results_table.md                 summary tables (mean, std)
fig_*.png                        result plots, Grad-CAM, compression
```
(Re-running the notebook writes these into `results/` and `figures/` subfolders.)

## Citation for the data

Dataset for Crack Detection in Images of Bricks and Masonry Using CNNs. Zenodo, record 6870108. CC BY 4.0.
