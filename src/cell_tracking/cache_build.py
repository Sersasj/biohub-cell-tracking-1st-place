from cell_tracking.common.settings import fill_paths
from cell_tracking.common.paths import package_root
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from cell_tracking.soon.cache_window import _VolumeWindow, _coords_at, _tmax
from cell_tracking.linker.cache import precompute_movie, list_cached_frames, read_frame_cache, load_movie_list
from cell_tracking.linker.occupancy import occupancy_frame_path, write_occupancy_from_maps
from cell_tracking.linker.soon_cache import soon_frame_path, write_soon_frame
from cell_tracking.detector.inference import load_unetcellpose_ensemble
from cell_tracking.soon.checkpoints import load_soon_crop
from cell_tracking.soon.crops import native_crop_size
from cell_tracking.soon.scoring import score_points, score_points_shared


def build_detections(weights, data_dir, movies, output, *, limit_frames=0):
    """Build detector and mask-intensity caches using the held-out detector."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    detector = load_unetcellpose_ensemble([str(weights)], device="cuda", tta="xy", expected_pool=2)
    for movie in movies:
        precompute_movie(
            detector,
            data_dir,
            movie,
            Path(output) / "detections",
            device="cuda",
            limit_t=limit_frames,
            include_time=True,
            include_appearance=False,
            include_geom=True,
            intensity_mask_dir=Path(output) / "intensity",
            intensity_bg_percentile=10.0,
        )
        print(f"detector cache: {movie}", flush=True)


def build_soon(weights, data_dir, cache_dir, movies, output, *, teacher=False, limit_frames=0, batch=128):
    """Build held-out soon scores and final-model occupancy sidecars."""
    net, meta = load_soon_crop(weights, device="cuda")
    crop_size = tuple(meta["crop_size"])
    native_size = native_crop_size(crop_size, net.xy_pool)
    empty = np.zeros((0, 3, 1, 1, 1), np.float32)
    for movie in movies:
        paths = list_cached_frames(cache_dir, movie)
        if not paths:
            raise FileNotFoundError(f"missing detector cache: {cache_dir}/{movie}")
        if limit_frames:
            paths = paths[:limit_frames]
        window = _VolumeWindow(str(Path(data_dir) / f"{movie}.zarr"), _tmax(str(Path(data_dir) / f"{movie}.zarr")))
        for index, path in enumerate(paths):
            cache = read_frame_cache(path)
            frame = int(np.asarray(cache["frame"]))
            coords = np.asarray(cache["coords_native"], np.float64)
            scores_path = soon_frame_path(Path(output) / "soon", movie, frame)
            occ_path = occupancy_frame_path(Path(output) / "occupancy", movie, frame)
            div_path = occupancy_frame_path(Path(output) / "division", movie, frame)
            required = [scores_path] if teacher else [scores_path, occ_path, div_path]
            if all(p.is_file() for p in required):
                continue
            dest_next = _coords_at(cache_dir, movie, paths, index + 1)
            dest_prev = _coords_at(cache_dir, movie, paths, index - 1)
            dest_next2 = _coords_at(cache_dir, movie, paths, index + 2)
            dest_prev2 = _coords_at(cache_dir, movie, paths, index - 2)
            if len(coords):
                prev, vol, nxt = window.window(frame)
                if teacher:
                    scores = score_points_shared(
                        [net],
                        vol,
                        coords,
                        crop_size=crop_size,
                        prev=prev,
                        nxt=nxt,
                        device="cuda",
                        batch=batch,
                        tta="xy",
                        autocast="fp16",
                    )
                    write_soon_frame(scores_path, scores)
                    window.evict(frame, keep=1)
                    continue
                scores, occ, div = score_points(
                    net,
                    vol,
                    coords,
                    crop_size=crop_size,
                    prev=prev,
                    nxt=nxt,
                    device="cuda",
                    batch=batch,
                    tta="xy",
                    autocast="fp16",
                )
                occ2 = div2 = None
                if not teacher:
                    prev2, _, nxt2 = window.window(frame, stride=2)
                    _, occ2, div2 = score_points(
                        net,
                        vol,
                        coords,
                        crop_size=crop_size,
                        prev=prev2,
                        nxt=nxt2,
                        device="cuda",
                        batch=batch,
                        tta="xy",
                        autocast="fp16",
                    )
                window.evict(frame, keep=1 if teacher else 2)
            else:
                scores = np.zeros((0, 3), np.float32)
                occ = div = occ2 = div2 = empty
            write_soon_frame(scores_path, scores)
            if not teacher:
                for target, maps, maps2 in ((occ_path, occ, occ2), (div_path, div, div2)):
                    write_occupancy_from_maps(
                        target,
                        maps,
                        coords,
                        dest_next,
                        dest_prev,
                        native_size,
                        frame=frame,
                        store_maps=False,
                        maps2=maps2,
                        dest_next2=dest_next2,
                        dest_prev2=dest_prev2,
                    )
        print(f"soon sidecars: {movie}", flush=True)


def cli():
    parser = argparse.ArgumentParser(description="Build held-out detector caches or soon sidecars")
    parser.add_argument("stage", choices=("detections", "teacher", "soon"))
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--weights-dir")
    parser.add_argument("--out-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--movies-file")
    parser.add_argument("--config", default="configs/caches.json")
    parser.add_argument("--limit-frames", type=int, default=0)
    args = parser.parse_args()
    _weights = {"detections": "detectors", "teacher": "soon_teacher", "soon": "soon"}[args.stage]
    _out = {"detections": "detection_cache", "teacher": "teacher_sidecars", "soon": "sidecars"}[args.stage]
    fill_paths(args, data_dir="{RAW_DATA_DIR}", weights_dir="{WORK_DIR}/" + _weights, out_dir="{WORK_DIR}/" + _out, cache_dir=None if args.stage == "detections" else "{WORK_DIR}/detection_cache/detections")
    config = Path(args.config).resolve()
    cfg = json.loads(config.read_text())
    expected = {
        "detector_tta": "xy",
        "soon_tta": "xy",
        "detector_precision": "fp32",
        "soon_precision": "fp16",
        "deterministic_detection": True,
        "soon_batch": 128,
        "include_time": True,
        "include_geometry": True,
        "include_appearance": False,
        "intensity_bg_percentile": 10.0,
        "stride2": True,
    }
    if cfg != expected:
        raise ValueError("cache configuration differs from the packaged recipe")
    movies = load_movie_list(args.movies_file or package_root(config) / "data" / "splits" / f"fold{args.fold}_val.txt")
    for movie in movies:
        if not (Path(args.data_dir) / f"{movie}.zarr").is_dir():
            raise FileNotFoundError(movie)
    weights = (
        Path(args.weights_dir)
        / f"fold{args.fold}"
        / (f"det_fold{args.fold}.ckpt" if args.stage == "detections" else "best.pt")
    )
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if args.stage != "detections" and (not args.cache_dir):
        parser.error("soon sidecars require --cache-dir")
    if not torch.cuda.is_available():
        raise RuntimeError("the reproduced cache recipe requires CUDA")
    manifest = {
        "stage": args.stage,
        "fold": args.fold,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "movies": sorted(movies),
        "limit_frames": args.limit_frames,
        "configuration": cfg,
    }
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    record = output / f"{args.stage}_fold{args.fold}.json"
    if record.exists() and json.loads(record.read_text()) != manifest:
        raise ValueError(f"existing cache was built with different inputs: {record}")
    record.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.stage == "detections":
        build_detections(weights, args.data_dir, movies, output, limit_frames=args.limit_frames)
    else:
        build_soon(
            weights,
            args.data_dir,
            args.cache_dir,
            movies,
            output,
            teacher=args.stage == "teacher",
            limit_frames=args.limit_frames,
            batch=cfg["soon_batch"],
        )


if __name__ == "__main__":
    cli()
