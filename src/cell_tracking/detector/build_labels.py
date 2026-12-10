from cell_tracking.common.settings import fill_paths
from cell_tracking.common.paths import package_root
import argparse
import json
from pathlib import Path
import shutil
import torch
from cell_tracking.detector.data import discover_movies
from cell_tracking.detector.points import build_track_map, gt_frames, point_labels, densify
from cell_tracking.detector.pseudo import build_movie_labels, instance_mean_prob
from cell_tracking.common.splits import TEST4
from cell_tracking.common.io import load_seg, load_volume, read_array_meta, save_seg, seg_file, unpool_labels
from cell_tracking.detector.inference import decode_instances, load_unetcellpose_ensemble
from cell_tracking.common.splits import read_movies


# External movies have no competition GEFF: Ultrack (all rounds) and ZebraHub (Round 2 only).
EXTERNAL_PREFIXES = ("ext_", "zsns")

def copy_sidecars(source, output):
    """Copy instance identities and annotation flags."""
    for suffix in (".ids.json", ".flags.json"):
        path = Path(source).with_name(Path(source).stem + suffix)
        if path.is_file():
            shutil.copyfile(path, output / path.name)


def build_round1(data_dir, painted_dir, output, movies):
    """Stamp all annotated frames, then let painted masks take precedence."""
    for name in sorted(movies):
        geff = data_dir / f"{name}.geff"
        shape = tuple(read_array_meta(data_dir / f"{name}.zarr")["shape"][1:])
        tracks = build_track_map(geff)
        frames = sorted((t for t, n in gt_frames(geff).items() if n > 0))
        if len(frames) > 100:
            raise ValueError(f"expected at most 100 annotated frames: {name}")
        for frame in frames:
            labels = point_labels(geff, frame, shape, track_map=tracks, radius_um=4.305)
            if labels.any():
                save_seg(output, name, frame, labels, compressed=True)
        print(f"point masks: {name}", flush=True)
    painted = discover_movies(str(painted_dir), str(data_dir))
    for name in sorted(painted):
        geff = data_dir / f"{name}.geff"
        tracks = build_track_map(geff)
        for frame in painted[name]:
            source = seg_file(painted_dir, name, frame)
            labels = load_seg(source)
            if geff.is_dir():
                labels, _ = densify(labels, geff, frame, track_map=tracks, radius_um=4.305)
            save_seg(output, name, frame, labels, compressed=True)
            copy_sidecars(source, output)
        print(f"painted masks: {name}", flush=True)


def build_round2(data_dir, painted_dir, output, movies, weights, limit_frames=0):
    """Overlay persistent five-teacher detections with GT and painted masks."""
    detector = load_unetcellpose_ensemble(weights, device="cuda", tta="xy", autocast="fp16", expected_pool=2)
    for name in sorted(movies):
        path = data_dir / f"{name}.zarr"
        metadata = read_array_meta(path)
        count = int(metadata["shape"][0])
        if limit_frames:
            count = min(count, limit_frames)
        decoded, painted = ([], [])
        for frame in range(count):
            volume = load_volume(path, frame, meta=metadata)

            def frame_at(offset):
                target = frame + offset
                return load_volume(path, target, meta=metadata) if 0 <= target < metadata["shape"][0] else None

            labels, prediction = decode_instances(detector, volume, device="cuda", frame_at=frame_at, _return_pred=True)
            confidence = instance_mean_prob(labels, prediction[detector.ch.prob])
            decoded.append((unpool_labels(labels, volume.shape, f=detector.pool), confidence))
            source = seg_file(painted_dir, name, frame)
            painted.append(load_seg(source) if source is not None else None)
            if source is not None:
                copy_sidecars(source, output)
        geff = data_dir / f"{name}.geff"
        labels, stats = build_movie_labels(
            decoded,
            geff if geff.is_dir() else None,
            min_prob=0.85,
            min_track_len=3,
            painted_frames=painted,
            recenter=True,
            radius_um=4.305,
        )
        for frame, label in enumerate(labels):
            if label is not None:
                save_seg(output, name, frame, label, compressed=True)
        print(f"pseudo masks: {name}: {stats}", flush=True)


def cli():
    parser = argparse.ArgumentParser(description="Build detector supervision from the historical painted snapshot")
    parser.add_argument("stage", choices=("round1", "round2"))
    parser.add_argument("--data-dir")
    parser.add_argument("--painted-dir")
    parser.add_argument("--out-dir")
    parser.add_argument("--weights-dir")
    parser.add_argument("--config", default="configs/labels.json")
    parser.add_argument("--movies-file")
    parser.add_argument("--limit-frames", type=int, default=0)
    args = parser.parse_args()
    fill_paths(args, data_dir="{RAW_DATA_DIR}" if args.stage == "round1" else "{COMBINED_DATA_DIR}", painted_dir="{PAINTED_MASK_DIR}", out_dir="{WORK_DIR}/labels_" + args.stage, weights_dir=None if args.stage == "round1" else "{WORK_DIR}/round1")
    config = Path(args.config).resolve()
    if json.loads(config.read_text()) != {
        "radius_um": 4.305,
        "frames_per_movie": 100,
        "min_probability": 0.85,
        "minimum_component_length": 3,
        "recenter": True,
        "tta": "xy",
        "precision": "fp16",
    }:
        raise ValueError("configuration differs from the packaged label recipe")
    data, painted, output = (Path(args.data_dir), Path(args.painted_dir), Path(args.out_dir))
    if not painted.is_dir() or not list(painted.glob("seg_*_t*")):
        raise FileNotFoundError(f"historical painted-mask snapshot is required: {painted}")
    names = read_movies(args.movies_file or package_root(config) / "data/splits/movies_round2_combined.txt")
    if args.stage == "round1":
        names = [name for name in names if not name.startswith(EXTERNAL_PREFIXES)]
    else:
        names = [name for name in names if name not in TEST4]
    for name in names:
        if not (data / f"{name}.zarr").is_dir():
            raise FileNotFoundError(data / f"{name}.zarr")
        if not name.startswith(EXTERNAL_PREFIXES) and (not (data / f"{name}.geff").is_dir()):
            raise FileNotFoundError(data / f"{name}.geff")
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "round1":
        build_round1(data, painted, output, names)
    else:
        if not args.weights_dir:
            parser.error("round2 requires --weights-dir")
        if not torch.cuda.is_available():
            raise RuntimeError("pseudo-label generation requires CUDA")
        weights = [Path(args.weights_dir) / f"fold{fold}" / f"det_fold{fold}.ckpt" for fold in range(5)]
        for path in weights:
            if not path.is_file():
                raise FileNotFoundError(path)
        build_round2(data, painted, output, names, weights, args.limit_frames)
