from cell_tracking.common.settings import fill_paths
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from cell_tracking.detector.inference import load_unetcellpose
from cell_tracking.soon.checkpoints import load_soon_crop
from cell_tracking.linker.link import load_edge_checkpoint


def assemble(detectors, soon, edges, output):
    """Validate and collect the fifteen trained models for inference."""
    sources = {}
    for fold in range(5):
        detector = Path(detectors) / f"fold{fold}" / f"det_fold{fold}.ckpt"
        crop = Path(soon) / f"fold{fold}" / "best.pt"
        linker = Path(edges) / f"fold{fold}" / "edge.pt"
        config = linker.parent / "config.json"
        for path in (detector, crop, linker, config):
            if not path.is_file():
                raise FileNotFoundError(path)
        net = load_unetcellpose(detector, device="cpu", expected_pool=2)
        if net.offsets != (0,) or net.meta["base"] != 24:
            raise ValueError(f"unexpected detector architecture: {detector}")
        del net
        net, metadata = load_soon_crop(crop, device="cpu")
        if tuple(metadata["crop_size"]) != (16, 64, 64) or net.num_registers != 4:
            raise ValueError(f"expected the final soon model: {crop}")
        del net
        net, cfg = load_edge_checkpoint(linker, device="cpu")
        if cfg["feat_dim"] != 39:
            raise ValueError(f"unexpected linker feature width: {linker}")
        del net
        sources[f"det_fold{fold}.ckpt"] = detector
        sources[f"soon_fold{fold}.pt"] = crop
        sources[f"edge_fold{fold}/edge.pt"] = linker
        sources[f"edge_fold{fold}/config.json"] = config
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"export directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, source in sources.items():
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        manifest[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def cli():
    parser = argparse.ArgumentParser(description="Collect trained folds into an inference bundle")
    parser.add_argument("--detectors")
    parser.add_argument("--soon")
    parser.add_argument("--edges")
    parser.add_argument("--out-dir")
    args = parser.parse_args()
    fill_paths(args, detectors="{WORK_DIR}/detectors", soon="{WORK_DIR}/soon", edges="{WORK_DIR}/edge", out_dir="{WORK_DIR}/trained_weights")
    assemble(args.detectors, args.soon, args.edges, args.out_dir)
