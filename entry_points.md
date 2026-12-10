# Entry points

Run from the release root. Every path comes from `SETTINGS.json` unless it is passed on the command line. See `README.md` for what each stage does and how long it takes.

## Data

```bash
python src/prepare_data.py annotations      # RAW_DATA_DIR + data/annotations -> WORK_DIR/annotated_data
python src/prepare_data.py ultrack          # 150 public Ultrack crops -> COMBINED_DATA_DIR
python src/prepare_data.py zebrahub         # 52 public ZebraHub crops -> COMBINED_DATA_DIR
python src/prepare_data.py mae-cubes        # COMBINED_DATA_DIR -> WORK_DIR/mae_cubes
```

`COMBINED_DATA_DIR` must also contain the 199 competition movies (`.zarr` and `.geff`), e.g. as symlinks to `RAW_DATA_DIR`.

## Training (in order)

```bash
python src/train_mae.py                                                   # -> WORK_DIR/mae
python src/build_labels.py round1                                         # needs PAINTED_MASK_DIR
for f in 0 1 2 3 4; do python src/train_detector.py --config configs/detector_round1.json --fold $f; done
python src/build_labels.py round2
for f in 0 1 2 3 4; do python src/train_detector.py --config configs/detector_round2.json --fold $f; done
for f in 0 1 2 3 4; do python src/build_caches.py detections --fold $f; done
# optional: rebuild the hard-negative list (default uses bundled data/hard_negatives/hard_neg.csv)
# for f in 0 1 2 3 4; do python src/train_soon.py --config configs/soon_teacher.json --fold $f; done
# for f in 0 1 2 3 4; do python src/build_caches.py teacher --fold $f; done
# python src/mine_hard_negatives.py                                        # -> WORK_DIR/hard_neg.csv
for f in 0 1 2 3 4; do python src/train_soon.py --config configs/soon.json --fold $f; done   # add --hard-neg-list runs/hard_neg.csv if rebuilt
for f in 0 1 2 3 4; do python src/build_caches.py soon --fold $f; done
for f in 0 1 2 3 4; do python src/train_edge.py --fold $f; done
python src/export_weights.py                                               # -> WORK_DIR/trained_weights
```

## Prediction

```bash
python src/infer.py                                                        # TEST_DATA_DIR + MODEL_DIR -> SUBMISSION_DIR/submission.csv
python src/infer.py --weights-dir runs/trained_weights                     # with newly trained models
```
