from cell_tracking.common.settings import fill_paths
from cell_tracking.common.paths import package_root
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from cell_tracking.linker.cache import load_movie_list, list_cached_frames
from cell_tracking.linker.soon_cache import soon_frame_path
from cell_tracking.soon.hard_negatives import mine_movie, write_rows


def _one(job):
    data_dir, movie, cache_dir, soon_dir = job
    return mine_movie(data_dir, movie, cache_dir, soon_dir, min_p=0.5, min_p_daughter=0.3, match_um=3.0)


def cli():
    parser = argparse.ArgumentParser(description="Mine held-out interphase hard negatives")
    parser.add_argument("--data-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--soon-dir")
    parser.add_argument("--out")
    parser.add_argument("--config", default="configs/hard_negatives.json")
    parser.add_argument("--movies-file")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    fill_paths(args, data_dir="{WORK_DIR}/annotated_data", cache_dir="{WORK_DIR}/detection_cache/detections", soon_dir="{WORK_DIR}/teacher_sidecars/soon", out="{WORK_DIR}/hard_neg.csv")
    config = Path(args.config).resolve()
    cfg = json.loads(config.read_text())
    if cfg != {"mother_min_probability": 0.5, "daughter_min_probability": 0.3, "match_um": 3.0}:
        raise ValueError("configuration differs from the packaged mining recipe")
    movies = sorted(load_movie_list(args.movies_file or package_root(config) / "data/splits/movies_folds195.txt"))
    if not movies:
        raise ValueError("empty movie list")
    for movie in movies:
        paths = list_cached_frames(args.cache_dir, movie)
        if not paths:
            raise FileNotFoundError(f"missing held-out detections: {movie}")
        for path in paths:
            frame = int(path.stem.removeprefix("frame_"))
            scores = soon_frame_path(args.soon_dir, movie, frame)
            if not scores.is_file():
                raise FileNotFoundError(f"missing held-out teacher scores: {scores}")
    jobs = [(args.data_dir, m, args.cache_dir, args.soon_dir) for m in movies]
    rows = []
    if args.workers == 1:
        results = map(_one, jobs)
        for movie, result in zip(movies, results):
            rows.extend(result)
            print(f"{movie}: {len(result)} hard negatives", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for movie, result in zip(movies, pool.map(_one, jobs)):
                rows.extend(result)
                print(f"{movie}: {len(result)} hard negatives", flush=True)
    write_rows(args.out, rows)
    print(f"wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    cli()
