import argparse
import concurrent.futures
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path
import numpy as np
import scipy.ndimage
import zarr
from cell_tracking.common.settings import fill_paths
from cell_tracking.common.io import normalize, pool_xy, set_pool


def annotation_overlay(raw_dir, labels_dir, output):
    """Combine raw movie links with the saved GEFF annotation snapshot."""
    raw_dir, labels_dir, output = (Path(raw_dir).resolve(), Path(labels_dir), Path(output))
    manifest = json.loads((labels_dir / "manifest.json").read_text())
    stores = sorted(labels_dir.glob("*.geff"))
    if {store.stem for store in stores} != set(manifest["movies"]):
        raise ValueError("annotation stores differ from the saved manifest")
    for relative, expected in manifest["files"].items():
        source = labels_dir / relative
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"annotation hash mismatch: {source}")
    for store in stores:
        movie = raw_dir / (store.stem + ".zarr")
        if not movie.is_dir():
            raise FileNotFoundError(movie)
        link = output / movie.name
        if link.exists() and link.resolve() != movie:
            raise FileExistsError(f"movie link points to a different input: {link}")
        destination = output / store.name
        if destination.exists():
            for relative, expected in manifest["files"].items():
                if relative.startswith(store.name + "/"):
                    if hashlib.sha256((output / relative).read_bytes()).hexdigest() != expected:
                        raise ValueError(f"existing annotation differs: {output / relative}")
    output.mkdir(parents=True, exist_ok=True)
    for store in stores:
        destination = output / store.name
        if not destination.exists():
            shutil.copytree(store, destination)
        movie = raw_dir / (store.stem + ".zarr")
        link = output / movie.name
        if not link.exists():
            link.symlink_to(movie, target_is_directory=True)
    (output / "annotation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def external_mae_cubes(raw_dir, movies_file, output):
    """Pool and normalise the exact external movies into reconstruction cubes."""
    names = [
        line.strip() for line in Path(movies_file).read_text().splitlines() if line.strip().startswith("ext_zebrafish_")
    ]
    if len(names) != 150 or len(set(names)) != 150:
        raise ValueError("expected the saved list of 150 external zebrafish movies")
    for name in names:
        path = Path(raw_dir) / f"{name}.zarr"
        if not path.is_dir():
            raise FileNotFoundError(path)
    set_pool(2)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name in sorted(names):
        path = Path(raw_dir) / f"{name}.zarr"
        if not path.is_dir():
            raise FileNotFoundError(path)
        array = zarr.open_group(str(path), mode="r")["0"]
        if array.shape != (10, 64, 256, 256):
            raise ValueError(f"{name}: expected (10,64,256,256), got {array.shape}")
        destination = output / name
        destination.mkdir(exist_ok=True)
        for t in range(10):
            target = destination / f"img_t{t}.npy"
            image = normalize(pool_xy(np.asarray(array[t]))).astype(np.float32)
            if target.exists():
                existing = np.load(target, allow_pickle=False)
                if existing.dtype != np.float32 or not np.array_equal(existing, image):
                    raise ValueError(f"existing MAE cube differs: {target}")
            else:
                temporary = target.with_suffix(".pending.npy")
                np.save(temporary, image)
                temporary.replace(target)
            manifest[str(target.relative_to(output))] = hashlib.sha256(target.read_bytes()).hexdigest()
        print(f"MAE cubes: {name}", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


ZEBRAHUB_URL = "https://public.czbiohub.org/royerlab/zebrahub/imaging/single-objective/ZSNS001_tail.ome.zarr/0"
ZEBRAHUB_BOX = (84, 237, 237)  # native ZYX voxels spanning one 64x256x256 competition volume


def zebrahub_movie_metadata(frames):
    return {
        "attributes": {
            "multiscales": [
                {
                    "version": "0.5",
                    "axes": [
                        {"name": "T", "type": "time", "unit": "second"},
                        {"name": "Z", "type": "space", "unit": "micrometer"},
                        {"name": "Y", "type": "space", "unit": "micrometer"},
                        {"name": "X", "type": "space", "unit": "micrometer"},
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.625, 0.40625, 0.40625]}],
                        }
                    ],
                    "name": "0",
                }
            ]
        },
        "zarr_format": 3,
        "consolidated_metadata": None,
        "node_type": "group",
    }


def zebrahub_movies(manifest, output, workers=8, keep_missing_frames=False):
    """Download the 52 Round 2 ZebraHub ZSNS001 tail movies and resample them to competition voxels.

    Boxes come from ``manifest``. The historical copy of one movie lost six frames during download
    and trained as zeros; they are zeroed again unless ``keep_missing_frames`` is set.
    """
    rows = list(csv.DictReader(open(manifest, newline="")))
    if len(rows) != 52:
        raise ValueError(f"expected 52 ZebraHub movies, got {len(rows)}")
    remote = zarr.open(ZEBRAHUB_URL, mode="r")
    wz, wy, wx = ZEBRAHUB_BOX
    zoom = (64 / wz, 256 / wy, 256 / wx)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        path = output / f"{row['movie']}.zarr"
        if (path / ".done").exists():
            continue
        t0, frames = int(row["t_start"]), int(row["n_frames"])
        z0, y0, x0 = int(row["z0"]), int(row["y0"]), int(row["x0"])
        zero = set() if keep_missing_frames else {int(t) for t in row["zero_frames"].split(";") if t}
        array = zarr.open_group(str(path), mode="w").create_array(
            "0", shape=(frames, 64, 256, 256), chunks=(1, 64, 256, 256), dtype="uint16"
        )

        def fetch(t):
            if t in zero:
                return t, np.zeros((64, 256, 256), np.uint16)
            raw = remote[t0 + t, 0, z0 : z0 + wz, y0 : y0 + wy, x0 : x0 + wx]
            volume = scipy.ndimage.zoom(raw.astype(np.float32), zoom, order=1)
            return t, np.clip(volume, 0, 65535).astype(np.uint16)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for t, volume in pool.map(fetch, range(frames)):
                array[t] = volume
        (path / "zarr.json").write_text(json.dumps(zebrahub_movie_metadata(frames), indent=2))
        (path / ".done").write_text("done\n")
        print(f"ZebraHub: {row['movie']}", flush=True)


ULTRACK_URL = "https://public.czbiohub.org/royerlab/ultrack/zebrafish_embryo.ome.zarr/0"
ULTRACK_SLAB = 128  # source Z chunk; each (frame, slab) is fetched once and shared by its tiles


def ultrack_movies(movies_file, output):
    """Download the 150 Ultrack zebrafish crops named in ``movies_file``.

    A name ``ext_zebrafish_t{t0}_{t1}_z{z}_y{y}_x{x}`` is a crop of frames t0..t1-1 and the
    64x256x256 box at (z, y, x) of the public recording, already at competition voxel size.
    """
    pattern = re.compile(r"ext_zebrafish_t(\d+)_(\d+)_z(\d+)_y(\d+)_x(\d+)$")
    names = [line.strip() for line in Path(movies_file).read_text().splitlines() if line.startswith("ext_zebrafish_")]
    if len(names) != 150:
        raise ValueError(f"expected 150 Ultrack movies, got {len(names)}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tiles = {}
    for name in names:
        if (output / f"{name}.zarr" / ".done").exists():
            continue
        t0, t1, z, y, x = (int(v) for v in pattern.match(name).groups())
        tiles.setdefault((t0, t1, z // ULTRACK_SLAB), []).append((name, z, y, x))
    remote = zarr.open(ULTRACK_URL, mode="r")
    for (t0, t1, slab), group in sorted(tiles.items()):
        buffers = {name: np.zeros((t1 - t0, 64, 256, 256), np.uint16) for name, *_ in group}
        z_start = slab * ULTRACK_SLAB
        for step, t in enumerate(range(t0, t1)):
            block = remote[t, 0, z_start : min(remote.shape[2], z_start + ULTRACK_SLAB)]
            for name, z, y, x in group:
                crop = block[z - z_start : z - z_start + 64, y : y + 256, x : x + 256]
                buffers[name][step, : crop.shape[0], : crop.shape[1], : crop.shape[2]] = crop
        for name, *_ in group:
            path = output / f"{name}.zarr"
            root = zarr.open_group(str(path), mode="w")
            root.attrs["multiscales"] = [
                {
                    "version": "0.4",
                    "axes": [
                        {"name": "T", "type": "time", "unit": "second"},
                        {"name": "Z", "type": "space", "unit": "micrometer"},
                        {"name": "Y", "type": "space", "unit": "micrometer"},
                        {"name": "X", "type": "space", "unit": "micrometer"},
                    ],
                    "datasets": [
                        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.625, 0.40625, 0.40625]}]}
                    ],
                    "name": "0",
                }
            ]
            root.create_array("0", shape=buffers[name].shape, chunks=(1, 64, 256, 256), dtype="uint16")[:] = buffers[name]
            (path / ".done").write_text("done\n")
            print(f"Ultrack: {name}", flush=True)


def cli():
    parser = argparse.ArgumentParser(description="Prepare fixed training inputs")
    stages = parser.add_subparsers(dest="stage", required=True)
    overlay = stages.add_parser("annotations")
    overlay.add_argument("--data-dir")
    overlay.add_argument("--annotations", default="data/annotations")
    overlay.add_argument("--out-dir")
    cubes = stages.add_parser("mae-cubes")
    cubes.add_argument("--data-dir")
    cubes.add_argument("--movies-file", default="data/splits/movies_round2_combined.txt")
    cubes.add_argument("--out-dir")
    zebrahub = stages.add_parser("zebrahub")
    zebrahub.add_argument("--manifest", default="data/splits/zebrahub_round2.csv")
    zebrahub.add_argument("--out-dir")
    zebrahub.add_argument("--workers", type=int, default=8)
    zebrahub.add_argument("--keep-missing-frames", action="store_true")
    ultrack = stages.add_parser("ultrack")
    ultrack.add_argument("--movies-file", default="data/splits/movies_round2_combined.txt")
    ultrack.add_argument("--out-dir")
    args = parser.parse_args()
    fill_paths(
        args,
        data_dir={"annotations": "{RAW_DATA_DIR}", "mae-cubes": "{COMBINED_DATA_DIR}"}.get(args.stage),
        out_dir={"annotations": "{WORK_DIR}/annotated_data", "mae-cubes": "{WORK_DIR}/mae_cubes"}.get(
            args.stage, "{COMBINED_DATA_DIR}"
        ),
    )
    if args.stage == "annotations":
        annotation_overlay(args.data_dir, args.annotations, args.out_dir)
    elif args.stage == "mae-cubes":
        external_mae_cubes(args.data_dir, args.movies_file, args.out_dir)
    elif args.stage == "ultrack":
        ultrack_movies(args.movies_file, args.out_dir)
    else:
        zebrahub_movies(args.manifest, args.out_dir, args.workers, args.keep_missing_frames)
