# FRECKLE

**Beyond Spatial Smoothing: Aligning Transcriptomic Heterogeneity for Gene Expression Prediction from Histopathology**

FRECKLE predicts 250 expression values per measured spot from an H&E slide. A frozen UNI2-h encoder supplies a CLS feature and four regional features. A trainable reader forms the spot embedding, aligns its cross-spot relationships to expression during training, and passes it through whole-slide attention and a gene prediction head.

This repository provides source code. Obtain images and processed targets from the benchmark authors and UNI2-h weights from the model provider under their respective access conditions. Keep inputs, generated features and trained checkpoints in your own working directory.

## Repository layout

```text
configs/                Initialization substreams and verified checkpoint compatibility
engine/                 Training, evaluation, and the protected relational objective
model/                  FRECKLE region reader, whole-slide attention and gene head
utils/                  Fold data loaders and source identity checks
scripts/                Sequential three-dataset benchmark runner
data.py                 Benchmark archive and feature-cache formats
extract_features.py     Frozen UNI2-h feature extraction
main.py                 Single-fold training, evaluation and dataset summary
requirements.txt        Pinned runtime dependencies
```

## 0. Environment

From the directory containing this README, create a Python 3.10 virtual environment on Linux x86-64. The reference setup uses Python 3.10.20, an NVIDIA A100 80 GB, PyTorch 2.7.1 with CUDA 11.8, and an NVIDIA driver compatible with that build (tested on 580.126.20). Each training process uses one visible GPU. The three datasets and eight folds can be run sequentially on one GPU. [Official PyTorch wheels](https://pytorch.org/get-started/previous-versions/)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu118 torch==2.7.1+cu118 torchvision==0.22.1+cu118
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda); assert torch.cuda.is_available()"
```

In the same shell, set the following to your own storage locations. `WORK` will hold generated artifacts outside the source directory.

```bash
WORK="$HOME/freckle-work"
DATA="$WORK/data"
WEIGHTS="$WORK/weights/uni2-h/pytorch_model.bin"
FEATURES="$WORK/features"
RUNS="$WORK/runs"
EVAL="$WORK/evaluation"
mkdir -p "$WORK"
```

## 1. Prepare the benchmark

Download the authors’ preprocessed `data.tar.gz` to `$WORK` and unpack it. The benchmark uses the supplied JPEG slides and SPCS-smoothed expression rescaled to the eight-neighbor reference. Reading the processed target as FP32 preserves its signed values and original gene order. [MERGE data instructions](https://github.com/ags3927/MERGE#download-data) · [Authors’ data archive](https://drive.google.com/file/d/1Q4fP4ofDessMtCJ0a4GYbN_1XhI_hfkq/view?usp=sharing)

```bash
tar -xf "$WORK/data.tar.gz" -C "$WORK"
```

The verified archive has SHA256 `89e863dee4278407544e6ede74654a064492bf2fe6148451cccca0c1c1b16f79` (1,208,597,608 bytes). Its compression is XZ, which GNU tar detects from the contents. Point `DATA` to the parent of `stnet`, `her2st` and `skin`. Each contains the following inputs. All files for one slide have the same stem.

```text
data/
  stnet/                 # likewise her2st/ and skin/
    wsi/                 # slide.jpg
    barcodes/            # slide.csv, ordered measured-spot barcodes
    tissue_positions/    # slide.csv, array row/column and full-resolution pixel coordinates
    features/            # slide.csv, 250 ordered gene names
    counts_spcs_to_8n/   # slide.npy, measured spots by genes
```

The sorted filenames in `barcodes/` define the slide list. ST-Net has 68 slides and 30,627 measured spots, HER2ST has 36 and 13,620, and SCC has 12 and 8,671. Use `scc` on the command line for the `skin/` directory. Print the exact slide list used for each dataset with the command below. Original study resources are available for [ST-Net](https://github.com/bryanhe/ST-Net), [HER2ST](https://github.com/almaan/her2st), and [SCC](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144240).

```bash
python -c 'import sys; from data import DATASETS, slide_names; print("\n".join(f"{d}: " + ", ".join(slide_names(sys.argv[1], d)) for d in DATASETS))' "$DATA"
```

## 2. Obtain the frozen encoder

**Prerequisite: UNI2-h access.** Sign in to Hugging Face with your own account, verify the institutional email required by the provider, and request access on the model page. Read and accept the terms yourself, then wait for approval. The provider specifies CC BY-NC-ND 4.0 and additional conditions for noncommercial academic research, attribution and redistribution. These conditions also describe derivatives. [UNI2-h model card and access terms](https://huggingface.co/MahmoodLab/UNI2-h)

After approval, authenticate interactively on the machine that will download the weights. The following commands use the CLI supplied by the pinned Hub client. Enter credentials only at the local interactive prompt. [Hugging Face CLI documentation](https://huggingface.co/docs/huggingface_hub/v0.26.2/guides/cli)

```bash
huggingface-cli login
huggingface-cli download MahmoodLab/UNI2-h pytorch_model.bin \
  --revision d517a8dd47902dd7c308b3c36f63bce47e7b9a43 \
  --local-dir "$WORK/weights/uni2-h"
sha256sum "$WEIGHTS"
```

Expected SHA256 is `6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e`. HTTP 401 or 403 during download calls for checking the signed-in account and its model approval. The extractor reads the local `pytorch_model.bin` offline, checks its digest and loads its tensors strictly. A missing path or different digest must be resolved before extraction.

## 3. Extract the features

```bash
for ds in stnet her2st scc; do
  python extract_features.py --dataset "$ds" --data-root "$DATA" \
    --weights "$WEIGHTS" --out "$FEATURES" --device cuda:0 || exit 1
done
```

The extractor reads measured spots in barcode order, crops a 256 × 256 RGB window at each recorded center, moves a boundary window inward, and resizes it to 224 × 224 with bilinear interpolation. The frozen encoder runs in evaluation mode with FP32 batches of 32. Its final normalized CLS token supplies the global feature. Skipping the CLS token and eight register tokens leaves a row-major 16 × 16 grid. Four 8 × 8 means give the top-left, top-right, bottom-left and bottom-right features. No extra L2 normalization is applied.

Each `$FEATURES/DATASET/SLIDE/` contains `cls.npy` (FP32, N × 1536), `regions.npy` (FP32, N × 4 × 1536), `coordinates.npy` (FP32, N × 2 array coordinates), `ids.npy` (ordered stable spot identifiers), and `manifest.json` (input, implementation and output checksums). The loader verifies file hashes, coordinates and IDs against the benchmark. A repeated extraction reuses a complete matching feature directory.

## 4. Train

For one fold, select a physical device with `CUDA_VISIBLE_DEVICES`. Inside the process it is `cuda:0`.

```bash
CUDA_VISIBLE_DEVICES=0 python main.py train --dataset stnet --fold 0 \
  --data-root "$DATA" --features "$FEATURES" --out "$RUNS"
```

Each fold starts from seed 3927. The model has 7,280,890 trainable parameters. Its auxiliary term is a row-wise forward KL on the pre-context embedding of each training slide, with temperature 0.1, a 50-pass linear ramp to 0.05, and a protected joint update to the two projection weights. Plain MSE drives the full model. Training runs for 1,500 complete passes with one Adam update per training slide. The cosine scheduler advances once per update and once again at each pass boundary.

The split shuffles sorted slides with eight-fold KFold and seed 3927. After each pass the model evaluates all measured spots on the outer held-out slides. Selection uses the earliest strict minimum of held-out plain MSE. The same outer fold supplies the reported benchmark. Only training slides contribute to gradients and relational targets.

To complete all 24 folds, use the benchmark runner. With a new output directory it cold-starts every fold. When an existing run has matching inputs and compatible code, it resumes at its last saved full pass or verifies completion.

```bash
bash scripts/run_benchmark.sh train "$DATA" "$FEATURES" "$RUNS"
```

Each `$RUNS/DATASET/fold_N/` contains `selected.pt`, `resume.pt`, the input and source identity in `run.json`, and pass history. The resume checkpoint includes the model, optimizer, scheduler, RNGs, data-loader state and incumbent selected weights. `complete.json` records the full budget and the selected file’s checksum. Resume only checkpoints created by your own run.

## 5. Evaluate and summarize

Replay the selected model for a single fold:

```bash
python main.py evaluate --dataset stnet --fold 0 --data-root "$DATA" \
  --features "$FEATURES" --checkpoint "$RUNS/stnet/fold_0/selected.pt" --out "$EVAL"
```

For the complete result, the runner evaluates all 24 selected checkpoints and prints the eight-fold means for each dataset:

```bash
bash scripts/run_benchmark.sh evaluate "$DATA" "$FEATURES" "$RUNS" "$EVAL"
```

To summarize previously evaluated folds again, run `python main.py summarize --runs "$EVAL"`. Fold records retain the training and evaluation source identifiers. The compatibility configuration binds exact, verified source digests while preserving dataset, split, gene, spot and feature identity checks.

Evaluation writes `metrics.json` and `predictions.npz` to `$EVAL/DATASET/fold_N/`. Within each fold, MSE and MAE weight every held-out spot–gene element equally. GenePCC computes a Pearson coefficient per gene across the pooled measured spots, assigns zero when its FP32 denominator is zero, and averages all 250 genes. Each dataset result averages the eight unrounded fold scores equally.

## Reproduced benchmark

Each entry is the mean of eight held-out folds at their selected checkpoints, rounded to four decimal places. MSE and MAE are lower-is-better. GenePCC is higher-is-better.

| Dataset | MSE | MAE | GenePCC |
|---|---:|---:|---:|
| ST-Net | 0.1120 | 0.2573 | 0.7305 |
| HER2ST | 0.5669 | 0.5763 | 0.5677 |
| SCC | 0.4410 | 0.5140 | 0.5954 |

Cold-start training from this source reproduced all 24 selected passes and all 72 unrounded fold scores from the reference runs. On the verified A100 setup, every saved held-out prediction matched the reference element for element.

## Acknowledgments

Please cite the original studies for the datasets, the MERGE and FEAST benchmark work, and the UNI model when using these resources. FRECKLE implements its own feature extraction, training and evaluation. The respective providers govern the use of their data and model weights. [MERGE](https://github.com/ags3927/MERGE) · [FEAST](https://github.com/starforTJ/FEAST/tree/c674f9e953d2eded911444cfb545be27c839cfc8) · [UNI and citation information](https://github.com/mahmoodlab/UNI)
