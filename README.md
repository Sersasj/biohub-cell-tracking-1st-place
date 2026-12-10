# Biohub cell tracking: first-place solution

Three stages detect nuclei, score impending divisions and link detections into lineages. Each stage uses five folds. The supplied weights reproduce the submitted inference pipeline.

## Layout

```text
configs/                 stage settings
src/
  cell_tracking/
    detector/            model, datasets, labels, training and detection
      pretrain/          detector MAE pretraining
    soon/                model, crops, targets, losses, training and scoring
    linker/              model (+ fork_head mixin), pair_features, scoring,
                         decode, graph, link, training
    common/              volumes, geometry, tracks, splits and path helpers
    preparation.py       saved annotation and pretraining-data preparation
    cache_build.py       pipeline cache and sidecar orchestration
    inference.py         end-to-end inference
    export.py            checkpoint export
  prepare_data.py
  build_labels.py
  train_mae.py
  train_detector.py
  train_soon.py
  build_caches.py
  mine_hard_negatives.py
  train_edge.py
  export_weights.py
  infer.py
data/annotations/        saved GEFF overlay and SHA-256 manifest
data/painted_masks/      583 hand-painted frames (compressed)
data/splits/             original movie and validation-frame lists
data/hard_negatives/     the exact mined hard-negative list used by the final soon nets
weights/                 fifteen shipped checkpoints and linker configs
kernel_repro/            Kaggle notebook that runs this package's inference
```

The import namespace is `cell_tracking`; UnetCellPose names the detector model. Stage packages own their model, data and training code; `common/` contains shared utilities.

The soon model lives in `cell_tracking/soon/model.py`; its CNN, attention blocks and FPN are in `encoder.py`, `attention.py` and `auxiliary.py` in that stage. Crop extraction, candidate construction and training targets also belong to the soon stage. Checkpoint I/O, scoring, losses and metrics each have their own module. The model retains the checkpoint's `spatial_pos` parameter even though forward does not read it: removing it would change checkpoint keys and the seeded initialization sequence.

## Hardware

| Machine | CPU | RAM | GPU | OS |
| --- | --- | --- | --- | --- |
| Local workstation | Intel Core i5-12400F (6 cores, 12 threads) | 32 GB | 1 × NVIDIA RTX 3090, 24 GB | Ubuntu 22.04.5 LTS on WSL2 (Windows) |
| University server | AMD Ryzen Threadripper PRO 7975WX | 256 GB | 1 × NVIDIA RTX 5000 Ada, 32 GB | Linux |

Training ran on both machines; all verification ran on the RTX 3090.

| Training time per fold | Workstation (RTX 3090) | University server (RTX 5000 Ada) |
| --- | --- | --- |
| Detector | ~9 h | ~4 h 30 |
| Soon Net | ~2 h 40 | ~1 h 15 |
| Linker | ~2 h 20 | ~1 h 30 |


## Paths: SETTINGS.json

`SETTINGS.json` is the only place that sets input and output locations. Relative paths resolve against this directory.

| Key | Contents |
| --- | --- |
| `RAW_DATA_DIR` | Competition `train/` (199 `.zarr` + `.geff`) |
| `TEST_DATA_DIR` | Competition `test/` |
| `COMBINED_DATA_DIR` | Competition movies plus the 202 external movies (Round 2 detector) |
| `PAINTED_MASK_DIR` | Hand-painted masks, bundled in `data/painted_masks/` (detector labels only) |
| `WORK_DIR` | Everything produced by training: labels, caches, checkpoints |
| `MODEL_DIR` | Trained weights used by `infer.py` (`weights/` ships the winning models) |
| `SUBMISSION_DIR` | `submission.csv` |

Every entry point fills any path argument you leave out from these keys, so the commands in `entry_points.md` need no paths. Arguments passed on the command line, as in the examples below, override them. Nothing in the inputs is modified; all outputs go under `WORK_DIR`, `COMBINED_DATA_DIR` (downloads only) and `SUBMISSION_DIR`. Start a fresh retraining with an empty `WORK_DIR`.

## Setup

Use Linux or WSL, Python 3.11 or 3.12 and an NVIDIA GPU. Commands below run from this directory. Dependencies are pinned in `pyproject.toml`; verification used Python 3.11, PyTorch 2.12.1 and an RTX 3090. CUDA version, GPU algorithms and data-loader scheduling can affect retraining results.

```bash
cd biohub-cell-tracking-1st-place
uv sync --frozen
source .venv/bin/activate
export MPLBACKEND=Agg
export RAW=input/train                         # RAW_DATA_DIR in SETTINGS.json
export COMBINED=input/train_combined           # COMBINED_DATA_DIR
export PAINTED=data/painted_masks              # PAINTED_MASK_DIR
```

`uv.lock` pins transitive dependencies. For pip, create a Python 3.11 environment, install `requirements.txt`, then install this package with `python -m pip install --no-deps -e .`.

Every entry point supports `--help`. Configs specify the released training workflow; incompatible architecture or missing checkpoint metadata produces an error. Legacy shipped detector checkpoints omit XY pooling metadata, so the serving/cache loaders supply the explicit recipe value, 2.

## Training logs

Add `--wandb-project biohub-cell-tracking` to `train_mae.py`, `train_detector.py`, `train_soon.py` or `train_edge.py` to enable W&B. Run names include the stage and fold. For example, after preparing the data and hard-negative list:

```bash
python src/train_soon.py --config configs/soon.json --fold 0 \
  --data-dir runs/annotated_data \
  --out-dir runs/soon/fold0 --wandb-project biohub-cell-tracking
```

Use `WANDB_MODE=offline` to save W&B logs locally. Without `--wandb-project`, training keeps its local console logs; detector and MAE training also write CSV logs. Checkpoint uploads are disabled.

Logging contains losses and their active components, learning rate where available, soon accuracy/auxiliary recall and detector recall/IoU/fitness. Soon best-checkpoint saving and early stopping use total validation loss only.

The released APIs implement the fixed architecture directly. Time features are always removed when reading legacy linker caches; there is no `drop_time_feats` training option. Saved checkpoint metadata still records the architecture needed by the inference loaders.

## Inference with the shipped weights

```bash
python src/infer.py \
  --data-dir /path/to/competition/test \
  --weights-dir weights \
  --work-dir runs/inference \
  --output runs/submission.csv
```

This runs all five detectors with XY flip TTA and fp16; all five soon nets with fp16, batch 64 and no TTA; and all five linkers with a consensus fork shortlist. Decoding uses dual assignment, greedy fork configurations, probability-ordered division refractory resolution, threshold 0.1, tier confidence 0.3, minimum tier length 3, line fitting and drift-aware gap closure (`max_gap=1`, `gap_um=4`, `gap_drift_um=30`).

Both are public on Kaggle:

- Notebook: [sersasj/biohub-1st-place-inference](https://www.kaggle.com/code/sersasj/biohub-1st-place-inference) (source in `kernel_repro/`). It runs `cell_tracking.inference` on the competition test set.
- Dataset: [sersasj/biohub-1st-place-reproduction](https://www.kaggle.com/datasets/sersasj/biohub-1st-place-reproduction). It holds the `cell_tracking` modules that inference imports, plus `weights/`.

Its output is byte-identical to the notebook submitted during the competition.

## Required training data

| Input | Contents |
| --- | --- |
| Competition training data | All 199 original `.zarr` movies and `.geff` stores |
| Combined movie directory | 199 competition, 150 Ultrack embryo and 52 ZebraHub tail movies: 401 raw stores, using the names in `data/splits/movies_round2_combined.txt` |
| Hand-painted masks | Bundled: `data/painted_masks/`, 583 frames (about 1,800 cells) as `seg_<movie>_t<frame>.npz` with identity sidecars and annotation flags |
| Saved annotation overlay | Bundled `data/annotations/`; use this snapshot for soon and linker training |

### Getting the data

Download the competition data from [Kaggle](https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/data) (accept the competition rules first, then set up a [Kaggle API token](https://www.kaggle.com/docs/api)):

```bash
pip install kaggle
kaggle competitions download -c biohub-cell-tracking-during-development -p input
unzip -q input/biohub-cell-tracking-during-development.zip -d input   # -> input/train, input/test
```

Then link the 199 competition movies into the combined directory and download the external movies into it:

```bash
mkdir -p "$COMBINED"
ln -s "$(realpath "$RAW")"/* "$COMBINED"/
```

The combined directory must retain the original competition GEFF stores. External movies have no competition GEFF. The 150 Ultrack movies have shape `(10,64,256,256)` and names beginning `ext_zebrafish_`. They are crops of the public Ultrack zebrafish embryo recording, already at competition voxel size; each name gives the frame window and box (`ext_zebrafish_t{start}_{end}_z{z}_y{y}_x{x}`). Download them with:

```bash
python src/prepare_data.py ultrack --out-dir "$COMBINED"
```

This reads about 200 full-plane source slabs (roughly 1.2 GB each), so expect a long download.

The 52 ZebraHub movies (`zsns001_tail_*`, shape `(20,64,256,256)`) were added for Round 2 only. They are crops of the public ZebraHub ZSNS001 tail recording, resampled to competition voxels; `data/splits/zebrahub_round2.csv` records each crop box. Download them into the combined directory with:

```bash
python src/prepare_data.py zebrahub --out-dir "$COMBINED"
```


The painted masks were hand-annotated during the competition and kept being edited after Round 1 labels were built. The bundled copy is the final version.

The exact fold lists contain **195 competition movies**. Four additional competition movies are excluded from MAE, detector training, soon training and linker training. The combined list has 401 names; excluding those four leaves **397 Round 2 training movies** (195 competition + 150 Ultrack + 52 ZebraHub). The matching saved-mask subset contains 22,031 labelled frames, 1,034 of them ZebraHub. MAE and Round 1 use only the competition and Ultrack movies. Validation folds contain 41/38/39/38/39 movies. Detector validation uses the saved ten-frame lists.

```bash
mkdir -p runs

python src/prepare_data.py annotations \
  --data-dir "$RAW" --annotations data/annotations \
  --out-dir runs/annotated_data
```

The last command verifies the annotation hashes, copies all 199 saved GEFF stores and links their raw movies. Historical division review/mining is represented by this fixed annotation input. Neither soon recipe uses an encoder pretraining checkpoint: both start from scratch.

## Dependency graph

```mermaid
flowchart TD
    C[Competition movies and original GEFF] --> M[Detector MAE]
    X[External movies] --> XC[1500 normalized MAE cubes]
    XC --> M
    C --> L[Point spheres then painted-mask overlay]
    P[Hand-painted masks] --> L
    L --> R[Round 1 detector: five folds]
    M --> R
    R --> Q[Five-teacher persistent pseudo labels]
    C --> Q
    X --> Q
    P --> Q
    Q --> D[Round 2 detector: five folds]
    M --> D
    D --> DC[Held-out detections and intensity]
    G[Saved GEFF overlay] --> H[Soon teacher: five folds from scratch]
    H --> HS[Held-out teacher scores]
    DC --> HS
    HS --> N[Hard-negative mining]
    G --> N
    N --> S[Final soon: five folds from scratch]
    G --> S
    S --> O[Held-out soon, occupancy and division sidecars]
    DC --> O
    O --> E[Linker: five folds]
    DC --> E
    G --> E
    D --> I[Inference]
    S --> I
    E --> I
```

Run folds sequentially on a shared GPU. Cache builders always route each validation movie to the model trained without that fold. OOF detection fields use **fp32**, whereas submission inference uses **fp16**. These are distinct recorded recipes.

## 1. Detector masked reconstruction

The 150 Ultrack movies form the external MAE corpus. Competition frames are split into 180 training and 15 reconstruction-validation movies. Together with 1,500 external frames, training contains 19,500 frames.

```bash
python src/prepare_data.py mae-cubes \
  --data-dir "$COMBINED" \
  --movies-file data/splits/movies_round2_combined.txt \
  --out-dir runs/mae_cubes

python src/train_mae.py --config configs/mae.json \
  --data-dir "$RAW" --external-cubes runs/mae_cubes \
  --out-dir runs/mae
```

Plain 3D U-Net, base 24, batch normalization/ReLU, XY pooling 2 and pooling stages `(1,2,2);(1,2,2);(2,2,2)`. Train 30 epochs, batch 4, seed 3, fp16, Adam LR 0.001, EMA 0.999. Zero-fill 50% masked blocks of size `(2,4,4)` in patches `(64,128,128)` and optimize masked MSE. `runs/mae/e30.pt` contains the EMA trunk and freshly initialized detector heads. Intermediate exports are `e10.pt` and `e20.pt`.

## 2. Round 1 detector teachers

Stamp radius-4.305 µm spheres at all annotated frames, then densify the hand-painted masks so painted voxels and background take precedence.

```bash
python src/build_labels.py round1 --config configs/labels.json \
  --data-dir "$RAW" --painted-dir "$PAINTED" \
  --out-dir runs/labels_round1

for fold in 0 1 2 3 4; do
  python src/train_detector.py --config configs/detector_round1.json \
    --fold "$fold" --data-dir "$RAW" --seg-dir runs/labels_round1 \
    --init-checkpoint runs/mae/e30.pt --out-dir "runs/round1/fold${fold}"
done
```

Batch 4, seed 3, fp16, LR 0.001, three warmup epochs followed by cosine decay, EMA 0.999, flow loss plus balanced probability BCE and deep supervision. Use all recorded geometric and photometric augmentations. All folds train 21 epochs. The released checkpoint is the epoch chosen from the original validation curves, fixed in the config as `selected_epochs` (zero-based 10/11/16/11/7) and exported as `det_fold<fold>.ckpt`; every epoch is also saved.

## 3. Persistent pseudo labels and final detectors

All five Round 1 teachers average detector fields with XY TTA and fp16. Preserve GT and painted instances; keep extra detections at mean probability ≥0.85 only when their linked component has at least three detections. Recall decoded masks by GT containment and recenter them; missed GT receives a radius-4.305 µm sphere.

```bash
python src/build_labels.py round2 --config configs/labels.json \
  --data-dir "$COMBINED" --painted-dir "$PAINTED" \
  --weights-dir runs/round1 --out-dir runs/labels_round2

for fold in 0 1 2 3 4; do
  python src/train_detector.py --config configs/detector_round2.json \
    --fold "$fold" --data-dir "$COMBINED" --seg-dir runs/labels_round2 \
    --init-checkpoint runs/mae/e30.pt --out-dir "runs/detectors/fold${fold}"
done
```

All final detectors start from MAE `e30.pt`, use the same detector loss/augmentation/optimizer recipe and train 21 epochs. Selected zero-based epochs are 15/12/16/13/15. Fold 4 preserves its 64-frame cache and one-frame validation limit; other folds use a 128-frame cache and the complete fixed validation-frame list.

## 4. Held-out detections and intensity

```bash
for fold in 0 1 2 3 4; do
  python src/build_caches.py detections --config configs/caches.json \
    --fold "$fold" --data-dir "$RAW" --weights-dir runs/detectors \
    --out-dir runs/detection_cache
done
```

Each movie uses its held-out detector with XY TTA, fp32 and deterministic detection settings. Store geometry/time features, no appearance features, and instance-mask intensity with background percentile 10. Outputs are `runs/detection_cache/detections/` and `intensity/`.

## 5. Hard-negative soon teachers and mining (optional)

Skip this step by default. `configs/soon.json` reads the bundled list `data/hard_negatives/hard_neg.csv`, the exact list used by the shipped soon nets. Run it only to rebuild the list from scratch, then pass `--hard-neg-list runs/hard_neg.csv` to step 6.

```bash
for fold in 0 1 2 3 4; do
  python src/train_soon.py --config configs/soon_teacher.json \
    --fold "$fold" --data-dir runs/annotated_data \
    --cache-dir "runs/soon_teacher/fold${fold}/crops" \
    --out-dir "runs/soon_teacher/fold${fold}"
done

for fold in 0 1 2 3 4; do
  python src/build_caches.py teacher --config configs/caches.json \
    --fold "$fold" --data-dir "$RAW" --weights-dir runs/soon_teacher \
    --cache-dir runs/detection_cache/detections --out-dir runs/teacher_sidecars
done

python src/mine_hard_negatives.py --config configs/hard_negatives.json \
  --data-dir runs/annotated_data --cache-dir runs/detection_cache/detections \
  --soon-dir runs/teacher_sidecars/soon --out runs/hard_neg.csv
```

The teacher has zero register tokens, bf16 training, balanced sampler v1, a 6,000-query negative stream and no extra affine/gamma/blur/low-resolution augmentation. OOF teacher scoring uses XY TTA, fp16 and batch 128. Mine unmatched interphase detections with mother probability ≥0.5 **or** daughter probability ≥0.3, using a 3 µm GT match. The historical mined list (2,492 rows across 168 movies) used by the shipped soon nets is bundled as `data/hard_negatives/hard_neg.csv`. Newly trained teachers can produce different rows.

## 6. Final soon nets

```bash
for fold in 0 1 2 3 4; do
  python src/train_soon.py --config configs/soon.json \
    --fold "$fold" --data-dir runs/annotated_data \
    --cache-dir "runs/soon/fold${fold}/crops" \
    --out-dir "runs/soon/fold${fold}"
done
```

Three intensity frames plus a Gaussian query channel; CNN base 16, feature width 96, middle pooling schedule, four transformer layers/four heads, bidirectional attention, dropout 0.2, query tag, RoPE θ32, SwiGLU and a class-aware auxiliary head. Actual model crops are **16×64×64**. GEFF candidate-list construction retains the historical **16×48×48** extent; both values are explicit in the configs.

Final models have four registers, fp16, a 6,600-query v2 sampler with equal random-negative/hard-negative/mother/daughter draws, a 2,500-query random-negative cap and no negative stream. AdamW uses LR 0.001 and weight decay 0.1; five warmup epochs, then cosine decay to 0.00005, batch 16, seed 0 and two-epoch-window EMA. Use the recorded jitter/rot90/photometric/stride augmentation, two supervised views, next-frame auxiliary division targets from real daughters only, CE label smoothing 0.1 and auxiliary weight 2 with balanced BCE/focal Tversky and zero top-k 512.

Train up to 100 epochs with patience 20 and select minimum total validation loss starting at epoch 10. The shipped models selected epochs 44/38/33/47/33; selection is data-dependent on retraining. `best.pt` retains all auxiliary weights. These weights are required for occupancy and division sidecars.

## 7. Final soon and occupancy sidecars

```bash
for fold in 0 1 2 3 4; do
  python src/build_caches.py soon --config configs/caches.json \
    --fold "$fold" --data-dir "$RAW" --weights-dir runs/soon \
    --cache-dir runs/detection_cache/detections --out-dir runs/sidecars
done
```

XY TTA, fp16 and batch 128. Generate stride-1 soon scores and stride-1/stride-2 sparse occupancy and class-aware division samples. Outputs are `runs/sidecars/soon`, `occupancy` and `division`. All sidecars must align with their exact detection caches; the linker entry checks every required frame file.

## 8. Linkers

```bash
for fold in 0 1 2 3 4; do
  python src/train_edge.py --config configs/edge.json \
    --fold "$fold" --data-dir runs/annotated_data \
    --cache-dir runs/detection_cache/detections \
    --soon-dir runs/sidecars/soon --intensity-dir runs/detection_cache/intensity \
    --occupancy-dir runs/sidecars/occupancy --division-dir runs/sidecars/division \
    --out-dir "runs/edge/fold${fold}"
done
```

39 node features after dropping the eight time features; hidden width 128, four attention heads/four blocks, dropout 0.3. Batch 4, seed 0, AdamW LR 0.0001/weight decay 0.01, ten epochs, cosine schedule and bias-corrected EMA 0.9999. Local support uses 30 µm or 16 nearest candidates, with local coarse-to-fine tissue flow (`k=20`). Fork training and serving top-k are both 16. Preserve dual NLL, hierarchical fork configuration and child losses, geometry/intensity/occupancy features, division oversampling 8, kind unwarping/tolerance and gap-1/gap-2 sampling weights 0.75/0.25 resampled each epoch. Kind label smoothing is zero. Export fixed epoch 9 to `edge.pt`.

## 9. Assemble and infer

```bash
python src/export_weights.py --detectors runs/detectors \
  --soon runs/soon --edges runs/edge --out-dir runs/trained_weights

python src/infer.py --data-dir /path/to/competition/test \
  --weights-dir runs/trained_weights --work-dir runs/trained_inference \
  --output runs/trained_submission.csv
```

Export requires all fifteen checkpoints, validates their loaders/architectures and writes a SHA-256 manifest. Retraining follows the released workflow; it does not promise identical tensors, selected soon epochs, mined negatives or final scores across CUDA environments. Use the shipped weights for exact submitted inference.

## Runtime and memory

Per-fold times are from the original training runs; MAE and teacher times are rough estimates. Times exclude downloads and can increase substantially with storage speed and crop preprocessing. Run one fold at a time.

| Stage | Approximate time | Measured peak GPU allocation / reservation |
| --- | --- | --- |
| MAE | Roughly 1–2 days for 30 epochs | 4.18 / 5.48 GiB |
| Round 1 detector | ~9 h/fold (RTX 3090), ~4 h 30 (RTX 5000 Ada) | 4.72 / 6.00 GiB |
| Round 2 detector | ~9 h/fold (RTX 3090), ~4 h 30 (RTX 5000 Ada) | 4.76 / 6.03 GiB |
| Soon teacher | Several hours/fold of optimization, plus repeated negative-crop preparation | 1.52 / 2.81 GiB |
| Final soon | ~2 h 40/fold (RTX 3090), ~1 h 15 (RTX 5000 Ada) | 1.56 / 2.86 GiB |
| Linker | ~2 h 20/fold (RTX 3090), ~1 h 30 (RTX 5000 Ada) | 1.19 / 1.81 GiB in the checked batch |
| Shipped inference | About 8 minutes for the two checked movies | Full-run peak not yet recorded |

Training GPU figures come from two optimizer steps at the recipe's batch size; they are not maximum guarantees for the entire corpus. Linker memory scales with detections per frame. Soon training pre-cuts and holds substantial host data, and the teacher also buffers streamed negatives. Full folds trained on the 32 GB workstation. External MAE cubes occupy about 6 GB. Preserve room for image data, crop caches, sidecars and epoch checkpoints.


## License

MIT License, see `LICENSE`.
