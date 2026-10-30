"""Build an OCR-balanced OSV-5M subset without changing the shared sample."""

import argparse
import hashlib
import json
import os
import pickle
import resource
import signal
import time
import zipfile
from urllib.request import urlretrieve
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree
from tqdm import tqdm

import g07.constants as C
from g07.data.osv5m import list_shard, load_splits, metadata_rows
from g07.interfaces import save_boxes
from g07.ocr import (
    DEFAULT_VERTICAL_MARGIN,
    classify_ocr,
    detect_text,
)



EARTH_RADIUS_KM = 6371.0088


def coordinates_to_xyz(coordinates):
    """
    Input:
        coordinates: N-by-2 array of latitude/longitude in degrees.
    Output:
        xyz: N-by-3 array of points on the unit sphere.
    """
    latitude = np.deg2rad(coordinates[:, 0])
    longitude = np.deg2rad(coordinates[:, 1])
    cos_latitude = np.cos(latitude)
    return np.column_stack((
        cos_latitude * np.cos(longitude),
        cos_latitude * np.sin(longitude),
        np.sin(latitude),
    ))


def label_urban_candidates(frame, min_population, max_distance_km, cities_path):
    """
    Input:
        frame: Candidate metadata with latitude and longitude columns.
        min_population: Minimum population of a nearby city.
        max_distance_km: Maximum great-circle distance to a city center.
        cities_path: Local GeoNames cities15000.txt file (downloaded if missing).
    Output:
        result: Copy of frame with a boolean urban_candidate column.
    """
    if not {"latitude", "longitude"}.issubset(frame.columns):
        raise ValueError("Urban sampling needs latitude/longitude metadata")
    if not cities_path.is_file():
        cities_path.parent.mkdir(parents=True, exist_ok=True)
        archive = cities_path.with_suffix(".zip")
        url = "https://download.geonames.org/export/dump/cities15000.zip"
        print(f"Downloading GeoNames city data: {url}")
        urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as source:
            with source.open("cities15000.txt") as handle:
                cities_path.write_bytes(handle.read())

    cities = pd.read_csv(
        cities_path,
        sep="\t",
        header=None,
        usecols=[4, 5, 14],
        names=["latitude", "longitude", "population"],
    )
    cities = cities[cities["population"] >= min_population]
    if cities.empty:
        raise ValueError("No GeoNames cities meet --min-city-population")

    city_xyz = coordinates_to_xyz(
        cities[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    )
    image_coords = frame[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    valid = np.isfinite(image_coords).all(axis=1)
    valid &= np.abs(np.nan_to_num(image_coords[:, 0])) <= 90
    valid &= np.abs(np.nan_to_num(image_coords[:, 1])) <= 180
    is_urban = np.zeros(len(frame), dtype=bool)
    tree = cKDTree(city_xyz)
    angular_radius = min(max_distance_km / EARTH_RADIUS_KM, np.pi)
    chord_radius = 2 * np.sin(angular_radius / 2)
    for indices in np.array_split(np.flatnonzero(valid),
                                  max(1, int(np.ceil(valid.sum() / 200_000)))):
        if len(indices) == 0:
            continue
        distances, _ = tree.query(
            coordinates_to_xyz(image_coords[indices]),
            k=1,
            distance_upper_bound=chord_radius,
            workers=-1,
        )
        is_urban[indices] = np.isfinite(distances)
    result = frame.copy()
    result["urban_candidate"] = is_urban
    return result


def mix_urban_candidates(frame, urban_fraction, seed):
    """
    Input:
        frame: Candidate metadata with urban_candidate classification.
        urban_fraction: Desired fraction of OCR attempts from urban candidates.
        seed: Seed for deterministic source ordering and interleaving.
    Output:
        result: Reordered candidates, never duplicated or dropped.
    """
    urban = frame[frame["urban_candidate"]].sample(
        frac=1, random_state=seed
    )
    other = frame[~frame["urban_candidate"]].sample(
        frac=1, random_state=seed + 1
    )
    rng = np.random.default_rng(seed)
    urban_indices = urban.index.to_numpy()
    other_indices = other.index.to_numpy()
    urban_pos = 0
    other_pos = 0
    ordering = []
    while urban_pos < len(urban_indices) or other_pos < len(other_indices):
        choose_urban = rng.random() < urban_fraction
        if (choose_urban and urban_pos < len(urban_indices)) or (
            other_pos >= len(other_indices)
        ):
            ordering.append(urban_indices[urban_pos])
            urban_pos += 1
        else:
            ordering.append(other_indices[other_pos])
            other_pos += 1
    return frame.loc[ordering]


def reservoir_add(bucket, entry, seen, limit, rng):
    """Uniformly retain `limit` examples from `seen` occurrences of this class."""
    if len(bucket) < limit:
        bucket.append(entry)
    else:
        index = int(rng.integers(seen))
        if index < limit:
            bucket[index] = entry


def save_checkpoint(path, state):
    """
    Input:
        path: destination checkpoint file
        state: sampling state to persist
    Output:
        return_value: None; state is written atomically
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def peak_ram_gb():
    """
    Input:
        None: Reads resource usage for the current process.
    Output:
        peak_gb: Peak resident memory in gigabytes on Linux.
    """
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


def gpu_memory_gb():
    """
    Input:
        None: Reads PyTorch CUDA allocation statistics if available.
    Output:
        memory: Peak allocated and reserved GPU memory in gigabytes.
    """
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return {
                "peak_allocated_gb": round(
                    torch.cuda.max_memory_allocated() / (1024 ** 3), 4
                ),
                "peak_reserved_gb": round(
                    torch.cuda.max_memory_reserved() / (1024 ** 3), 4
                ),
            }
    except (ImportError, RuntimeError):
        pass
    return {"peak_allocated_gb": None, "peak_reserved_gb": None}


def performance_summary(metrics, seen, scanned):
    """
    Input:
        metrics: Cumulative scan timings and event counts.
        seen: Detection counts for each OCR category.
        scanned: Total candidate count including failures.
    Output:
        result: JSON-serializable performance measurements.
    """
    processed = sum(seen.values())
    measured_scanned = metrics["profiled_scanned"]
    scan_seconds = metrics["scan_seconds"]
    ocr_count = metrics["ocr_count"]
    return {
        "scan_seconds": round(scan_seconds, 3),
        "profiled_candidates_examined": measured_scanned,
        "throughput_images_per_second": round(
            measured_scanned / scan_seconds, 4
        ) if scan_seconds > 0 else None,
        "mean_image_load_seconds": round(
            metrics["load_seconds"] / metrics["load_count"], 6
        ) if metrics["load_count"] else None,
        "mean_ocr_seconds": round(
            metrics["ocr_seconds"] / ocr_count, 6
        ) if ocr_count else None,
        "total_image_load_seconds": round(metrics["load_seconds"], 3),
        "total_ocr_seconds": round(metrics["ocr_seconds"], 3),
        "checkpoint_seconds": round(metrics["checkpoint_seconds"], 3),
        "checkpoint_count": metrics["checkpoint_count"],
        "peak_ram_gb": round(peak_ram_gb(), 4),
        "gpu_memory": gpu_memory_gb(),
        "category_rates": {
            category: round(count / processed, 6) if processed else None
            for category, count in seen.items()
        },
    }


def collect_balanced(
    candidates, read_image, reader, with_text, without_text, confidence, seed,
    checkpoint_path=None, checkpoint_minutes=10, max_hours=None, resume=False,
    checkpoint_key=None, allow_quota_increase=False,
    vertical_margin=DEFAULT_VERTICAL_MARGIN,
):
    """
    Input:
        candidates: deterministic, ordered candidate metadata records
        read_image: callable returning an RGB image array for a row
        reader: OCR reader instance
        with_text: target count of images with text
        without_text: target count of images without text
        confidence: OCR confidence threshold
        seed: random generator seed
        checkpoint_path: optional path for restart-safe state
        checkpoint_minutes: time between durable checkpoints
        max_hours: optional maximum scanning runtime per invocation
        resume: restore saved sampling state when True
        checkpoint_key: identity of this run's input data and configuration
        allow_quota_increase: allow larger quotas on resume, keeping saved samples
        vertical_margin: top/bottom metatext zone fraction
        horizontal_margin: left/right metatext zone fraction
        banner_width: minimum width fraction for top/bottom banners
    Output:
        return_value: selected records and sampling statistics
    """
    if resume and checkpoint_path is None:
        raise ValueError("--resume requires a checkpoint path")
    rng = np.random.default_rng(seed)
    quotas = {"text": with_text, "no_text": without_text}
    buckets = {name: [] for name in quotas}
    seen = {name: 0 for name in quotas}
    failures = []
    scanned = 0
    scanned_urban = 0
    quotas_increased = False
    metrics = {
        "scan_seconds": 0.0,
        "profiled_scanned": 0,
        "load_seconds": 0.0,
        "load_count": 0,
        "ocr_seconds": 0.0,
        "ocr_count": 0,
        "checkpoint_seconds": 0.0,
        "checkpoint_count": 0,
    }
    if resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"No checkpoint found: {checkpoint_path}")
        # Checkpoints are local pickle files: never load one from an untrusted source.
        with checkpoint_path.open("rb") as handle:
            state = pickle.load(handle)
        stored_key = state.get("key")
        if state.get("version") != 3 or not isinstance(stored_key, dict):
            raise ValueError("Unsupported checkpoint format")
        quota_names = ("with_text", "without_text")
        stable_key = {key: value for key, value in checkpoint_key.items()
                      if key not in quota_names}
        stored_stable_key = {key: value for key, value in stored_key.items()
                             if key not in quota_names}
        if stable_key != stored_stable_key:
            raise ValueError("Checkpoint does not match this dataset or run settings")
        previous_quotas = {name: stored_key[name] for name in quota_names}
        requested_quotas = {name: checkpoint_key[name] for name in quota_names}
        if any(requested_quotas[name] < previous_quotas[name]
               for name in quota_names):
            raise ValueError("Quota decreases are not supported on resume")
        quotas_increased = any(requested_quotas[name] > previous_quotas[name]
                               for name in quota_names)
        if quotas_increased and not allow_quota_increase:
            raise ValueError(
                "Increasing quotas requires --allow-quota-increase with --resume"
            )
        if quotas_increased:
            print(
                "WARNING: Expanding existing reservoirs without replaying earlier "
                "OCR candidates. The resulting enlarged sample is not a uniform "
                "reservoir sample of all previously scanned candidates."
            )
        scanned = state["scanned"]
        scanned_urban = state.get("scanned_urban", 0)
        buckets = state["buckets"]
        seen = state["seen"]
        failures = state["failures"]
        # Older checkpoints have no performance fields; preserve their sampling state.
        metrics.update(state.get("performance_metrics", {}))
        rng.bit_generator.state = state["rng_state"]
        if scanned > len(candidates):
            raise ValueError("Checkpoint position exceeds the candidate pool")

    started = time.monotonic()
    deadline = started + max_hours * 3600 if max_hours is not None else None
    next_checkpoint = started + checkpoint_minutes * 60
    stop_requested = False
    stop_reason = None

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    def persist():
        if checkpoint_path is not None:
            checkpoint_started = time.monotonic()
            # Count the write before serializing; its duration is recorded afterward.
            metrics["checkpoint_count"] += 1
            save_checkpoint(checkpoint_path, {
                "version": 3,
                "key": checkpoint_key,
                "scanned": scanned,
                "scanned_urban": scanned_urban,
                "buckets": buckets,
                "seen": seen,
                "failures": failures,
                "rng_state": rng.bit_generator.state,
                "performance_metrics": metrics,
            })
            metrics["checkpoint_seconds"] += time.monotonic() - checkpoint_started

    previous_handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        if hasattr(signal, "signal"):
            try:
                previous_handlers[signum] = signal.signal(signum, request_stop)
            except ValueError:
                pass  # Signal handlers are only supported in the main thread.
    try:
        with tqdm(candidates[scanned:], desc="OCR candidates", unit="img") as progress:
            progress.set_postfix_str(
                f"text={seen['text']}/{with_text}, "
                f"no_text={seen['no_text']}/{without_text}"
            )
            for row in progress:
                if all(seen[name] >= limit for name, limit in quotas.items()):
                    stop_reason = "targets_met"
                    break
                if stop_requested or (deadline is not None and time.monotonic() >= deadline):
                    stop_reason = "interrupted" if stop_requested else "time_limit"
                    break
                load_started = time.monotonic()
                try:
                    image = read_image(row)
                    metrics["load_seconds"] += time.monotonic() - load_started
                    metrics["load_count"] += 1
                    ocr_started = time.monotonic()
                    try:
                        item, detections = detect_text(
                            image, reader, str(row["id"]), confidence,
                            return_detections=True,
                        )
                    finally:
                        metrics["ocr_seconds"] += time.monotonic() - ocr_started
                        metrics["ocr_count"] += 1
                except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                    failures.append({"image_id": str(row["id"]), "error": str(exc)})
                else:
                    _, overlay_labels = classify_ocr(
                        detections,
                        item.height,
                        vertical_margin=vertical_margin,
                    )
                    for detection, is_overlay in zip(detections, overlay_labels):
                        detection["is_metatext"] = is_overlay
                        detection["region_type"] = (
                            "metatext" if is_overlay else "scene_text"
                        )
                    # Box.label remains "text" for compatibility with the shared
                    # interface; OCR region labels are saved in ocr_text.json.
                    # All OCR-positive images belong to the text quota,
                    # regardless of whether the regions are metatext.
                    category = "text" if item.boxes else "no_text"
                    seen[category] += 1
                    if quotas[category]:
                        reservoir_add(
                            buckets[category], (row, item, detections, category),
                            seen[category], quotas[category], rng
                        )
                scanned += 1
                scanned_urban += int(row.get("urban_candidate", False))
                metrics["profiled_scanned"] += 1
                progress.set_postfix_str(
                    f"text={seen['text']}/{with_text}, "
                    f"no_text={seen['no_text']}/{without_text}"
                )
                if checkpoint_path is not None and time.monotonic() >= next_checkpoint:
                    persist()
                    next_checkpoint = time.monotonic() + checkpoint_minutes * 60
    finally:
        metrics["scan_seconds"] += time.monotonic() - started
        persist()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)

    targets_met = all(seen[name] >= limit for name, limit in quotas.items())
    if stop_reason is None:
        stop_reason = "targets_met" if targets_met else "candidate_pool_exhausted"
    selected = sum((buckets[name] for name in quotas), [])
    # Shuffle a copy with a separate RNG so saving output never changes resume state.
    shuffle_rng = np.random.default_rng(seed)
    shuffle_rng.shuffle(selected)
    selected_urban = sum(
        bool(row.get("urban_candidate", False)) for row, _, _, _ in selected
    )
    return selected, {
        "candidates_examined": scanned,
        "urban_candidates_examined": scanned_urban,
        "other_candidates_examined": scanned - scanned_urban,
        "urban_fraction_examined": round(scanned_urban / scanned, 6) if scanned else None,
        "selected_urban": selected_urban,
        "selected_other": len(selected) - selected_urban,
        "selected_urban_fraction": (
            round(selected_urban / len(selected), 6) if selected else None
        ),
        "images_ocr_processed": sum(seen.values()),
        "detected_with_text": seen["text"],
        "detected_without_text": seen["no_text"],
        "selected_with_text": len(buckets["text"]),
        "selected_without_text": len(buckets["no_text"]),
        "target_with_text": with_text,
        "target_without_text": without_text,
        "failed_count": len(failures),
        "failed": failures,
        "targets_met": targets_met,
        "stop_reason": stop_reason,
        "can_resume": scanned < len(candidates),
        "quota_increased_on_resume": bool(resume and quotas_increased),
        "performance": performance_summary(metrics, seen, scanned),
    }




def export_selected_images(frame, read_bytes, image_root):
    """
    Input:
        frame: Selected-image manifest with image paths and categories.
        read_bytes: Callable returning source image bytes for a manifest row.
        image_root: Root directory for OSV-5M image paths.
    Output:
        result: Number copied, skipped, and duration of image export.
    """
    started = time.monotonic()
    copied = 0
    skipped = 0
    for row in tqdm(frame.to_dict("records"), desc="Export selected images", unit="img"):
        relative = Path(row["image_path"])
        target = image_root / relative
        if target.is_file():
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        try:
            temporary.write_bytes(read_bytes(row))
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        copied += 1
    return {
        "copied": copied,
        "skipped_existing": skipped,
        "total": len(frame),
        "seconds": round(time.monotonic() - started, 3),
    }


def export_images_only(args):
    """
    Input:
        args: Command-line arguments identifying an existing OCR export.
    Output:
        result: None; writes selected images without running OCR.
    """
    out_dir = C.OUTPUT_DIR / args.output_name / args.split
    manifest_path = out_dir / "splits.parquet"
    stats_path = out_dir / "stats.json"
    if not manifest_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError(
            f"Missing manifest or stats in {out_dir}; run OCR sampling first"
        )
    frame = pd.read_parquet(manifest_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    source = stats["source"]
    zips = []
    try:
        if source == "sample":
            if "source_image_path" not in frame.columns:
                raise ValueError(
                    "Sample-based export requires source_image_path in the manifest"
                )

            def read_bytes(row):
                return (C.OSV5M / row["source_image_path"]).read_bytes()
        elif source == "shards":
            split = "test" if stats["split"] == "test" else "train"
            selected_ids = set(frame["id"].astype(str))
            members = {}
            for shard in stats["shards"]:
                zf, names = list_shard(split, shard)
                zips.append(zf)
                for image_id, member_name in names.items():
                    if str(image_id) in selected_ids:
                        members[str(image_id)] = (zf, member_name)

            def read_bytes(row):
                zf, member_name = members[str(row["id"])]
                return zf.read(member_name)
        else:
            raise ValueError(f"Unsupported source in stats.json: {source}")

        result = export_selected_images(frame, read_bytes, C.OSV5M)
        print(json.dumps(result, indent=2))
    finally:
        for zf in zips:
            zf.close()


def main():
    main_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-text", type=int, default=None)
    parser.add_argument("--without-text", type=int, default=None)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train",
                        help="Source dataset split; val uses train shard pool, like make_sample")
    parser.add_argument("--source", choices=("shards", "sample"), default="shards",
                        help="Randomize whole shard pool (default) or the existing shared sample")
    parser.add_argument("--shards", nargs="+", default=list(C.SHARDS))
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--confidence", type=float, default=0.3)
    parser.add_argument("--vertical-margin", type=float, default=0.10,
                        help="Top/bottom edge fraction for metatext (default: 0.10)")
    parser.add_argument("--urban-fraction", type=float, default=0.0,
                        help="Fraction of OCR candidates to draw from urban locations "
                             "(default: 0, original uniform sampling)")
    parser.add_argument("--min-city-population", type=int, default=100_000)
    parser.add_argument("--max-city-distance-km", type=float, default=5.0)
    parser.add_argument("--cities-path", type=Path,
                        default=C.INPUT_DIR / "geonames" / "cities15000.txt")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for EasyOCR if available")
    parser.add_argument("--output-name", default="ocr_balanced",
                        help="Subfolder name under output/ and input/osv5m/images/")
    parser.add_argument("--max-hours", type=float, default=None,
                        help="Stop OCR scanning after this many hours and save partial output")
    parser.add_argument("--checkpoint-minutes", type=float, default=10,
                        help="Save restart-safe progress at this interval (default: 10)")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from a previously saved checkpoint")
    parser.add_argument("--allow-quota-increase", action="store_true",
                        help="Permit larger category quotas on resume; earlier discarded "
                             "OCR candidates are not replayed")
    parser.add_argument("--download-images", action="store_true",
                        help="Copy selected images after saving annotations (default: off)")
    parser.add_argument("--export-images-only", action="store_true",
                        help="Copy selected images using existing splits.parquet; skip OCR")
    args = parser.parse_args()
    if args.allow_quota_increase and not args.resume:
        parser.error("--allow-quota-increase requires --resume")
    if not args.export_images_only and (args.with_text is None or args.without_text is None):
        parser.error("--with-text and --without-text are required for OCR scanning")
    if not args.export_images_only and (min(args.with_text, args.without_text) < 0
            or not (args.with_text + args.without_text)):
        parser.error("quotas must be nonnegative, with at least one positive")
    if not 0 <= args.urban_fraction <= 1:
        parser.error("--urban-fraction must be in [0, 1]")
    if args.min_city_population < 15_000:
        parser.error("--min-city-population must be >= 15000 for cities15000")
    if args.max_city_distance_km < 0:
        parser.error("--max-city-distance-km must be nonnegative")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be in [0, 1]")
    if not 0 <= args.vertical_margin < 0.5:
        parser.error("--vertical-margin must be in [0, 0.5)")
    if not args.output_name or Path(args.output_name).name != args.output_name or args.output_name in (".", "..", "sample"):
        parser.error("--output-name must be a safe single directory name other than 'sample'")

    if args.max_hours is not None and args.max_hours <= 0:
        parser.error("--max-hours must be positive")
    if args.checkpoint_minutes <= 0:
        parser.error("--checkpoint-minutes must be positive")

    if args.export_images_only:
        export_images_only(args)
        return

    import easyocr

    zips = []
    try:
        if args.source == "sample":
            frame = load_splits()
            frame = frame[frame.split == args.split].copy()
            if frame.empty:
                parser.error("No matching rows in the existing sample")

            def read_bytes(row):
                return (C.OSV5M / row["image_path"]).read_bytes()
        else:
            # OSV-5M has official train/test sets; validation is drawn from train.
            official_split = "test" if args.split == "test" else "train"
            members = {}
            for shard in args.shards:
                zf, names = list_shard(official_split, shard)
                zips.append(zf)
                for image_id, member_name in names.items():
                    members[image_id] = (zf, member_name)
            if not members:
                parser.error("No images found in selected shards")
            frame = metadata_rows(official_split, set(members), tuple(args.shards))
            frame = frame[frame.id.isin(members)].drop_duplicates(subset="id").copy()

            # Prevent a new train set from sharing sequences with the existing
            # validation/test sample if such a sample is available.
            if args.split == "train" and C.SPLITS_PATH.exists():
                shared = load_splits()
                holdout = shared[shared.split.isin(("val", "test"))]
                frame = frame[~frame.sequence.isin(holdout.sequence)]

            def read_bytes(row):
                zf, member_name = members[str(row["id"])]
                return zf.read(member_name)

        if frame.empty:
            parser.error("No eligible candidates")
        if args.urban_fraction > 0:
            frame = label_urban_candidates(
                frame,
                min_population=args.min_city_population,
                max_distance_km=args.max_city_distance_km,
                cities_path=args.cities_path,
            )
            print(
                "Candidate pool: "
                f"{int(frame['urban_candidate'].sum()):,} urban / "
                f"{int((~frame['urban_candidate']).sum()):,} other"
            )
            frame = mix_urban_candidates(frame, args.urban_fraction, args.seed)
        else:
            # Preserve the original sample order when urban sampling is disabled.
            frame = frame.sample(frac=1, random_state=args.seed)
        candidates = frame.to_dict("records")
        from io import BytesIO

        def read_image(row):
            with Image.open(BytesIO(read_bytes(row))) as src:
                return np.asarray(src.convert("RGB"))

        out_dir = C.OUTPUT_DIR / args.output_name / args.split
        out_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = out_dir / "sampling_checkpoint.pkl"
        if checkpoint_path.exists() and not args.resume:
            parser.error(
                f"Checkpoint already exists at {checkpoint_path}; use --resume "
                "or remove the checkpoint to start a new run"
            )
        candidate_ids = (str(row["id"]) for row in candidates)
        candidate_digest = hashlib.sha256(
            "\n".join(candidate_ids).encode("utf-8")
        ).hexdigest()
        checkpoint_key = {
            "candidate_digest": candidate_digest,
            "split": args.split,
            "source": args.source,
            "shards": args.shards if args.source == "shards" else [],
            "with_text": args.with_text,
            "without_text": args.without_text,
            "classification_version": 3,
            "vertical_margin": args.vertical_margin,
            "confidence": args.confidence,
            "seed": args.seed,
            "urban_fraction": args.urban_fraction,
            "min_city_population": args.min_city_population if args.urban_fraction else None,
            "max_city_distance_km": (
                args.max_city_distance_km if args.urban_fraction else None
            ),
        }
        reader_started = time.monotonic()
        reader = easyocr.Reader(["en"], gpu=args.gpu)
        reader_seconds = time.monotonic() - reader_started
        selected, stats = collect_balanced(
            candidates, read_image, reader, args.with_text, args.without_text,
            args.confidence, args.seed, checkpoint_path=checkpoint_path,
            checkpoint_minutes=args.checkpoint_minutes, max_hours=args.max_hours,
            resume=args.resume, checkpoint_key=checkpoint_key,
            allow_quota_increase=args.allow_quota_increase,
            vertical_margin=args.vertical_margin,
        )

        image_dir = C.OSV5M / "images" / args.output_name / args.split
        out_dir.mkdir(parents=True, exist_ok=True)
        export_started = time.monotonic()
        output_rows = []
        boxes = []
        ocr_records = []
        for row, item, detections, category in tqdm(
            selected, desc="Prepare selected annotations"
        ):
            target = image_dir / category / f"{row['id']}.jpg"
            record = dict(row)
            if args.source == "sample":
                record["source_image_path"] = str(row["image_path"])
            record["split"] = args.split
            record["image_path"] = str(target.relative_to(C.OSV5M))
            record["has_text"] = bool(item.boxes)
            record["text_category"] = category
            record["metatext_only"] = bool(detections) and all(
                detection["is_metatext"] for detection in detections
            )
            record["has_scene_text"] = any(
                not detection["is_metatext"] for detection in detections
            )
            record["has_metatext"] = any(
                detection["is_metatext"] for detection in detections
            )
            record["ocr_text"] = " ".join(
                detection["text"] for detection in detections
            )
            record["n_text_boxes"] = len(item.boxes)
            record["n_scene_text_boxes"] = sum(
                not detection["is_metatext"] for detection in detections
            )
            record["n_metatext_boxes"] = sum(
                detection["is_metatext"] for detection in detections
            )
            output_rows.append(record)
            boxes.append(item)
            ocr_records.append({"image_id": str(row["id"]),
                                "category": category, "detections": detections})

        # Preserve all original OSV metadata, plus the OCR labels.
        result = pd.DataFrame(output_rows)
        result.to_parquet(out_dir / "splits.parquet", index=False)
        save_boxes(boxes, out_dir / "boxes.json")
        (out_dir / "ocr_text.json").write_text(
            json.dumps(ocr_records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        export_seconds = time.monotonic() - export_started
        stats["performance"].update({
            "ocr_reader_initialization_seconds": round(reader_seconds, 3),
            "export_seconds": round(export_seconds, 3),
            "peak_ram_gb": round(peak_ram_gb(), 4),
            "gpu_memory": gpu_memory_gb(),
        })
        stats.update({"split": args.split, "source": args.source, "shards": args.shards,
                      "seed": args.seed, "confidence_threshold": args.confidence,
                      "vertical_margin": args.vertical_margin,
                      "candidate_pool_size": len(candidates),
                      "urban_sampling": {
                          "requested_fraction": args.urban_fraction,
                          "min_city_population": args.min_city_population,
                          "max_city_distance_km": args.max_city_distance_km,
                      }})
        stats["performance"]["invocation_elapsed_seconds"] = round(
            time.monotonic() - main_started, 3
        )
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
        if args.download_images:
            if args.source == "sample":
                def export_read_bytes(row):
                    return (C.OSV5M / row["source_image_path"]).read_bytes()
            else:
                export_read_bytes = read_bytes
            export_result = export_selected_images(result, export_read_bytes, C.OSV5M)
            stats["performance"]["image_export_seconds"] = export_result["seconds"]
            stats["image_export"] = export_result
            (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))
        print("->", out_dir)
        if not stats["targets_met"]:
            print(f"WARNING: targets incomplete ({stats['stop_reason']}); "
                  "partial results saved; use --resume to continue if candidates remain")
    finally:
        for zf in zips:
            zf.close()


if __name__ == "__main__":
    main()
