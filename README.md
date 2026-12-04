# PUSL3123 W1 Set Exercises: CIFAR-10 MLP and CNN experiments

Source code for the four exercises in the W1 brief. Each notebook is self-contained and reproduces the results quoted in the report.

| Notebook | Exercise | What it does |
| --- | --- | --- |
| `Exercise_1_MLP.ipynb` | 1. MLP classifier | 3-trainable-layer MLP; training, validation and test performance; loss plots |
| `Exercise_2_CNN.ipynb` | 2. CNN classifier | 3-trainable-layer CNN; MLP vs CNN comparison; filters, feature maps, PCA, translation test |
| `Exercise_3_Regularisation.ipynb` | 3. Regularisation | Baseline vs dropout vs augmentation (then combined); generalisation gap, robustness, calibration |
| `Exercise_4_Width_Depth.ipynb` | 4. Width and depth | 3 widths and 3 depths; accuracy, training loss, parameters, MACs, GPU time, gradient flow |
| `evaluation.py` | all | Shared metrics, plots and experiment runner, imported by every notebook |

## Requirements

- Google Colab with a **T4 GPU** (Runtime → Change runtime type → T4 GPU). Every result in the report was produced this way.
- Python 3.10+, PyTorch 2.x, torchvision, NumPy, pandas, Matplotlib. All of these are preinstalled on Colab; `requirements.txt` lists them for running elsewhere.
- Internet access for the first run, which downloads CIFAR-10 (about 170 MB) into `data/`.

## How to reproduce the results

1. Open a notebook in Colab (File → Upload notebook).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Open the **Files** panel on the left and upload `evaluation.py` next to the notebook.
4. Choose **Runtime → Run all**.
5. When it finishes, download `outputs_exN.zip` from the Files panel. It holds every table, figure, set of trained weights and test-set predictions for that notebook.

Each notebook runs on its own; no Google Drive mount is needed. Where a notebook needs another exercise's model (Exercise 2 compares against the Exercise 1 MLP), it reloads that model from `outputs/` if present, and otherwise retrains it with the identical, deterministic procedure.

**Run order** (only if all notebooks share one folder, for example local Jupyter): 1 → 2 → 3 → 4. Later notebooks then reuse earlier results instead of retraining them.

**Approximate run times on a T4**

| Notebook | Official runs only (`RUN_EXTENSIONS = False`) | With extensions (default) |
| --- | --- | --- |
| Exercise 1 | 5 min | 15 min |
| Exercise 2 | 15 min | 40 min |
| Exercise 3 | 25 min | 110 min |
| Exercise 4 | 40 min | 120 min |

**After a Colab disconnect,** run all again. Finished runs are saved immediately and are reloaded, not retrained (the notebook prints `[resume] ...`).

## Fixed experimental settings (identical in every notebook)

The first eight code cells of every notebook are the team's shared starter and are byte-for-byte identical:

- `SEED = 42` for Python, NumPy and PyTorch, with deterministic cuDNN
- CIFAR-10 standard partitions: 50,000 training images split once (seed 42) into **45,000 training / 5,000 validation**; the **10,000 test** images are never used for training, tuning or model selection
- inputs normalised to [-1, 1]; augmentation (flip, rotation up to 10°, translation up to 10%) is applied to training images only, and only in Exercise 3
- `BATCH_SIZE = 64`, `EPOCHS = 15`, `nn.CrossEntropyLoss()`, `torch.optim.Adam(lr = 0.001)`
- `set_seed(SEED)` and fresh `get_dataloaders(...)` before every model

**Official vs extension results.** Seed 42 is the official run in every exercise. Cells marked **Extension** go beyond the fixed settings:
- seeds 43 and 44, used to measure run-to-run variation
- the pixel-permutation test (Exercise 2)
- the dropout-rate sweep, the augmentation-component runs and 30-epoch training (Exercise 3)

Extensions never change the official numbers. Set `RUN_EXTENSIONS = False` in each notebook's settings cell to skip them.

## How results are measured

- **Final model.** Every headline number comes from the model after the final epoch.
- **Generalisation gap.** Accuracy on the clean training images (eval mode, no augmentation, no dropout) minus test accuracy. The running training accuracy logged during an epoch is not used for the gap.
- **Test accuracy.** Reported with a 95% Wilson confidence interval. "Model A beats model B" is claimed only when McNemar's test gives p < 0.05, or when the 3-seed means differ by more than twice the pooled seed standard deviation.
- **Other metrics.** Macro and weighted precision, recall and F1; top-2 and top-3 accuracy; confusion matrices; expected calibration error; multiply-accumulates (MACs) per image; pure GPU compute time per batch.

## Output files (in `outputs/`)

| File pattern | Contents |
| --- | --- |
| `exN_summary.csv` / `.json` | one row per run and seed: every metric |
| `exN_history.csv` | one row per run, seed and epoch: losses, accuracies, learning rate, epoch time |
| `exN_<run>_seed<s>_per_class.csv` | per-class precision, recall, F1 and support |
| `exN_*_table.csv`, `exN_*.csv` | the analysis tables quoted in the report |
| `figures/exN_*.png` | every figure in the report (300 dpi) |
| `weights/*.pt`, `preds/*.npz` | trained weights (final and minimum-validation-loss) and test predictions |

## References for code

Model definitions and training loops follow the module's lab notebooks and the PyTorch tutorials (Paszke et al., 2019). Generative AI tools were used in an assistive role, including help with code structure, review and documentation, as declared in the signed AI declaration appendix of the report. Every line was checked, run and understood by the group.
