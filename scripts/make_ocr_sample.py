"""Build an OCR-balanced OSV-5M subset without changing the shared sample."""

import argparse
import contextlib
import hashlib
import json
import os
import pickle
import resource
import shutil
import signal
import sqlite3
import time
import zipfile
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.spatial import cKDTree
from tqdm import tqdm

import g07.constants as C
from g07.data.osv5m import list_shard, load_splits, metadata_rows
from g07.ocr import (
    DEFAULT_VERTICAL_MARGIN,
    classify_ocr,
    detect_text,
)

EARTH_RADIUS_KM = 6371.0088


class BoundedShardReader:
    """Keep a bounded number of ZIP archives and their indexes open."""

    def __init__(self, split, max_open=2):
        self.split = split
        self.max_open = max_open
        self.cache = OrderedDict()

    def read(self, shard, image_id):
        shard = str(shard)
        if shard in self.cache:
            zf, names = self.cache.pop(shard)
        else:
            zf, names = list_shard(self.split, shard)
        self.cache[shard] = (zf, names)
        while len(self.cache) > self.max_open:
            _, (old_zip, _) = self.cache.popitem(last=False)
            old_zip.close()
        member = names.get(str(image_id))
        if member is None:
            raise FileNotFoundError(f"Image {image_id} missing from shard {shard}")
        return zf.read(member)

    def close(self):
        for zf, _ in self.cache.values():
            zf.close()
        self.cache.clear()


def make_output_record(row, item, detections, category, args, image_dir):
    """Build the original per-image metadata record without changing its schema."""
    record = dict(row)
    if args.source == "sample":
        record["source_image_path"] = str(row["image_path"])
    record["split"] = args.split
    record["image_path"] = str((image_dir / category / f"{row['id']}.jpg").relative_to(C.OSV5M))
    record["has_text"] = bool(item.boxes)
    record["text_category"] = category
    record["metatext_only"] = bool(detections) and all(
        detection["is_metatext"] for detection in detections
    )
    record["has_scene_text"] = any(not d["is_metatext"] for d in detections)
    record["has_metatext"] = any(d["is_metatext"] for d in detections)
    record["ocr_text"] = " ".join(d["text"] for d in detections)
    record["n_text_boxes"] = len(item.boxes)
    record["n_scene_text_boxes"] = sum(not d["is_metatext"] for d in detections)
    record["n_metatext_boxes"] = sum(d["is_metatext"] for d in detections)
    return record


class DiskReservoir:
    """SQLite-backed uniform reservoirs with transactionally saved scan position."""

    def __init__(self, path, key, quotas, seed, resume, allow_quota_increase):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not resume:
            raise FileExistsError(
                f"Sampling database already exists: {path}; use --resume or a new output name"
            )
        if resume and not path.exists():
            raise FileNotFoundError(f"No sampling database found: {path}")
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS state (name TEXT PRIMARY KEY, payload BLOB NOT NULL)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS selected ("
            "category TEXT NOT NULL, slot INTEGER NOT NULL, payload BLOB NOT NULL, "
            "PRIMARY KEY (category, slot))"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS failures ("
            "candidate_index INTEGER PRIMARY KEY, image_id TEXT, error TEXT)"
        )
        self.key = key
        self.quotas = quotas
        self.rng = np.random.default_rng(seed)
        self.scanned = 0
        self.scanned_urban = 0
        self.seen = {"text": 0, "no_text": 0}
        self.counts = {"text": 0, "no_text": 0}
        self.failures_count = 0
        self.metrics = {
            "scan_seconds": 0.0,
            "profiled_scanned": 0,
            "load_seconds": 0.0,
            "load_count": 0,
            "ocr_seconds": 0.0,
            "ocr_count": 0,
            "checkpoint_seconds": 0.0,
            "checkpoint_count": 0,
        }
        self.quotas_increased = False
        self.quotas_decreased = False
        if resume:
            state_row = self.conn.execute(
                "SELECT payload FROM state WHERE name = 'progress'"
            ).fetchone()
            if state_row is None:
                raise ValueError("Missing transactionally committed sampling state")
            state = pickle.loads(state_row[0])
            if state["version"] != 4:
                raise ValueError("Unsupported SQLite state version")
            quota_names = ("with_text", "without_text")

            def stable(data):
                """
                Input:
                    data: Sampling checkpoint settings.
                Output:
                    result: Settings excluding quota counts.
                """
                return {name: value for name, value in data.items() if name not in quota_names}

            if stable(state["key"]) != stable(key):
                raise ValueError("Checkpoint does not match dataset or settings")
            previous = [state["key"][name] for name in quota_names]
            current = [key[name] for name in quota_names]
            self.quotas_decreased = any(
                new < old for new, old in zip(current, previous, strict=True)
            )
            self.quotas_increased = any(
                new > old for new, old in zip(current, previous, strict=True)
            )
            if self.quotas_increased and not allow_quota_increase:
                raise ValueError("Quota increases require --allow-quota-increase")
            if self.quotas_increased:
                print(
                    "WARNING: Increasing quotas does not replay previously discarded "
                    "candidates; the enlarged reservoir is not fully uniform."
                )
            self.scanned = state["scanned"]
            self.scanned_urban = state["scanned_urban"]
            self.seen = state["seen"]
            self.counts = state["counts"]
            self.failures_count = state["failures_count"]
            self.metrics.update(state["metrics"])
            self.rng.bit_generator.state = state["rng_state"]
            if self.quotas_decreased:
                for category, limit in self.quotas.items():
                    self.reduce_quota(category, limit)
                self.commit()
        else:
            self.commit()

    def reduce_quota(self, category, limit):
        """
        Input:
            category: Reservoir category to reduce.
            limit: New maximum number of retained entries.
        Output:
            return_value: None; retained entries are uniformly downsampled.
        """
        count = self.counts[category]
        if count <= limit:
            return

        retained_slots = set(
            int(slot) for slot in self.rng.choice(count, size=limit, replace=False)
        )
        empty_slots = [slot for slot in range(limit) if slot not in retained_slots]
        moved_slots = sorted(slot for slot in retained_slots if slot >= limit)

        self.conn.executemany(
            "DELETE FROM selected WHERE category = ? AND slot = ?",
            ((category, slot) for slot in empty_slots),
        )
        self.conn.executemany(
            "UPDATE selected SET slot = ? WHERE category = ? AND slot = ?",
            (
                (destination, category, origin)
                for destination, origin in zip(empty_slots, moved_slots, strict=True)
            ),
        )
        self.conn.execute(
            "DELETE FROM selected WHERE category = ? AND slot >= ?",
            (category, limit),
        )
        self.counts[category] = limit
        print(f"Reduced {category} reservoir: {count:,} -> {limit:,} images")

    def add(self, category, row, item, detections):
        self.seen[category] += 1
        limit = self.quotas[category]
        if limit == 0:
            return
        if self.counts[category] < limit:
            slot = self.counts[category]
            self.counts[category] += 1
        else:
            slot = int(self.rng.integers(self.seen[category]))
            if slot >= limit:
                return
        entry = (row, item, detections, category)
        self.conn.execute(
            "INSERT OR REPLACE INTO selected (category, slot, payload) VALUES (?, ?, ?)",
            (category, slot, sqlite3.Binary(pickle.dumps(entry, protocol=5))),
        )

    def add_failure(self, candidate_index, image_id, error):
        self.failures_count += 1
        self.conn.execute(
            "INSERT OR REPLACE INTO failures VALUES (?, ?, ?)",
            (candidate_index, str(image_id), str(error)),
        )

    def commit(self):
        state = {
            "version": 4,
            "key": self.key,
            "scanned": self.scanned,
            "scanned_urban": self.scanned_urban,
            "seen": self.seen,
            "counts": self.counts,
            "failures_count": self.failures_count,
            "metrics": self.metrics,
            "rng_state": self.rng.bit_generator.state,
        }
        self.conn.execute(
            "INSERT OR REPLACE INTO state (name, payload) VALUES ('progress', ?)",
            (sqlite3.Binary(pickle.dumps(state, protocol=5)),),
        )
        self.conn.commit()

    def selected_entries(self, seed):
        """Iterate selected rows in reproducibly shuffled order, without loading payloads."""
        # Slot IDs are small compared with the stored OCR annotation payloads.
        slots = self.conn.execute(
            "SELECT category, slot FROM selected ORDER BY category, slot"
        ).fetchall()
        rng = np.random.default_rng(seed)
        rng.shuffle(slots)
        for category, slot in slots:
            (payload,) = self.conn.execute(
                "SELECT payload FROM selected WHERE category = ? AND slot = ?",
                (category, slot),
            ).fetchone()
            yield pickle.loads(payload)

    def failure_records(self, limit=1000):
        return [
            {"image_id": image_id, "error": error}
            for image_id, error in self.conn.execute(
                "SELECT image_id, error FROM failures ORDER BY candidate_index LIMIT ?",
                (limit,),
            )
        ]

    def close(self):
        self.conn.close()


def collect_balanced_disk(
    candidates,
    read_image,
    reader,
    with_text,
    without_text,
    confidence,
    seed,
    database_path,
    checkpoint_key,
    checkpoint_minutes=10,
    max_hours=None,
    resume=False,
    allow_quota_increase=False,
    vertical_margin=DEFAULT_VERTICAL_MARGIN,
):
    """Scan candidates into a restart-safe SQLite reservoir and return its statistics."""
    quotas = {"text": with_text, "no_text": without_text}
    store = DiskReservoir(database_path, checkpoint_key, quotas, seed, resume, allow_quota_increase)
    if store.scanned > len(candidates):
        store.close()
        raise ValueError("Checkpoint position exceeds the candidate pool")
    started = time.monotonic()
    next_checkpoint = started + checkpoint_minutes * 60
    deadline = started + max_hours * 3600 if max_hours is not None else None
    stop_requested = False
    stop_reason = None

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    def persist():
        checkpoint_started = time.monotonic()
        store.metrics["checkpoint_count"] += 1
        store.commit()
        store.metrics["checkpoint_seconds"] += time.monotonic() - checkpoint_started

    handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError):
            handlers[signum] = signal.signal(signum, request_stop)
    try:
        with tqdm(candidates[store.scanned :], desc="OCR candidates", unit="img") as progress:
            for row in progress:
                if all(store.seen[name] >= limit for name, limit in quotas.items()):
                    stop_reason = "targets_met"
                    break
                if stop_requested or (deadline is not None and time.monotonic() >= deadline):
                    stop_reason = "interrupted" if stop_requested else "time_limit"
                    break
                load_started = time.monotonic()
                try:
                    image = read_image(row)
                    store.metrics["load_seconds"] += time.monotonic() - load_started
                    store.metrics["load_count"] += 1
                    ocr_started = time.monotonic()
                    try:
                        item, detections = detect_text(
                            image,
                            reader,
                            str(row["id"]),
                            confidence,
                            return_detections=True,
                        )
                    finally:
                        store.metrics["ocr_seconds"] += time.monotonic() - ocr_started
                        store.metrics["ocr_count"] += 1
                except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                    store.add_failure(store.scanned, row["id"], str(exc))
                else:
                    _, overlay_labels = classify_ocr(
                        detections, item.height, vertical_margin=vertical_margin
                    )
                    for detection, is_overlay in zip(detections, overlay_labels, strict=True):
                        detection["is_metatext"] = is_overlay
                        detection["region_type"] = "metatext" if is_overlay else "scene_text"
                    category = "text" if item.boxes else "no_text"
                    store.add(category, row, item, detections)
                store.scanned += 1
                store.scanned_urban += int(row.get("urban_candidate", False))
                store.metrics["profiled_scanned"] += 1
                progress.set_postfix_str(
                    f"text={store.seen['text']}/{with_text}, "
                    f"no_text={store.seen['no_text']}/{without_text}"
                )
                # Bound the amount of uncommitted work to 100 images.
                if store.scanned % 100 == 0 or time.monotonic() >= next_checkpoint:
                    persist()
                    next_checkpoint = time.monotonic() + checkpoint_minutes * 60
    finally:
        store.metrics["scan_seconds"] += time.monotonic() - started
        persist()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)

    targets_met = all(store.seen[name] >= limit for name, limit in quotas.items())
    if stop_reason is None:
        stop_reason = "targets_met" if targets_met else "candidate_pool_exhausted"
    selected_urban = 0
    # SQL aggregation over unpickled entry records would be costly; count the
    # selected urban flag once during export instead.
    stats = {
        "candidates_examined": store.scanned,
        "urban_candidates_examined": store.scanned_urban,
        "other_candidates_examined": store.scanned - store.scanned_urban,
        "urban_fraction_examined": (
            round(store.scanned_urban / store.scanned, 6) if store.scanned else None
        ),
        "selected_urban": selected_urban,
        "selected_other": sum(store.counts.values()),
        "selected_urban_fraction": None,
        "images_ocr_processed": sum(store.seen.values()),
        "detected_with_text": store.seen["text"],
        "detected_without_text": store.seen["no_text"],
        "selected_with_text": store.counts["text"],
        "selected_without_text": store.counts["no_text"],
        "target_with_text": with_text,
        "target_without_text": without_text,
        "failed_count": store.failures_count,
        "failed": store.failure_records(),
        "failed_list_truncated": store.failures_count > 1000,
        "targets_met": targets_met,
        "stop_reason": stop_reason,
        "can_resume": store.scanned < len(candidates),
        "quota_increased_on_resume": bool(resume and store.quotas_increased),
        "quota_decreased_on_resume": bool(resume and store.quotas_decreased),
        "performance": performance_summary(store.metrics, store.seen, store.scanned),
    }
    return store, stats


def build_export_schema(record, metadata_dtypes=None):
    """
    Input:
        record: Example output record containing all expected metadata keys.
        metadata_dtypes: Optional pandas dtypes from the candidate metadata.
    Output:
        schema: Fixed PyArrow schema used for every export batch.
    """

    metadata_dtypes = metadata_dtypes or {}
    boolean_columns = {
        "urban_candidate",
        "has_text",
        "metatext_only",
        "has_scene_text",
        "has_metatext",
    }
    integer_columns = {
        "n_text_boxes",
        "n_scene_text_boxes",
        "n_metatext_boxes",
    }
    float_columns = {"latitude", "longitude"}
    string_columns = {
        "id",
        "sequence",
        "sub-region",
        "unique_sub-region",
    }

    fields = []
    for name in record:
        dtype = metadata_dtypes.get(name)
        if name in string_columns:
            arrow_type = pa.string()
        elif name in boolean_columns:
            arrow_type = pa.bool_()
        elif name in integer_columns:
            arrow_type = pa.int64()
        elif name in float_columns:
            arrow_type = pa.float64()
        elif dtype is not None and pd.api.types.is_bool_dtype(dtype):
            arrow_type = pa.bool_()
        elif dtype is not None and pd.api.types.is_integer_dtype(dtype):
            arrow_type = pa.int64()
        elif dtype is not None and pd.api.types.is_float_dtype(dtype):
            arrow_type = pa.float64()
        else:
            # Object/mixed columns must be strings across ALL batches.
            arrow_type = pa.string()
        fields.append(pa.field(name, arrow_type))
    return pa.schema(fields)


def normalize_export_record(record, schema):
    """
    Input:
        record: Original metadata with OCR fields added.
        schema: Fixed PyArrow schema for this export.
    Output:
        normalized: Record with stable scalar types and missing values.
    """

    normalized = {}
    for field in schema:
        value = record.get(field.name)
        if value is None:
            normalized[field.name] = None
            continue
        if isinstance(value, (list, tuple, dict)):
            value = json.dumps(value, ensure_ascii=False, default=str)
        else:
            try:
                if bool(pd.isna(value)):
                    normalized[field.name] = None
                    continue
            except (TypeError, ValueError):
                value = json.dumps(value, ensure_ascii=False, default=str)

        if pa.types.is_string(field.type):
            normalized[field.name] = str(value)
        elif pa.types.is_boolean(field.type):
            normalized[field.name] = bool(value)
        elif pa.types.is_integer(field.type):
            normalized[field.name] = int(value)
        elif pa.types.is_floating(field.type):
            normalized[field.name] = float(value)
        else:
            normalized[field.name] = value
    return normalized


def export_disk_results(
    store,
    args,
    out_dir,
    image_dir,
    batch_size=2000,
    metadata_dtypes=None,
):
    """
    Input:
        store: SQLite-backed selected OCR records.
        args: Sampling command-line configuration.
        out_dir: Output directory for annotations and Parquet metadata.
        image_dir: Destination directory used for image paths.
        batch_size: Number of records written per Parquet row group.
        metadata_dtypes: Original candidate metadata column dtypes.
    Output:
        result: Number exported, urban count, and export duration.
    """

    started = time.monotonic()
    writer = None
    schema = None
    batch = []
    selected_urban = 0
    selected_count = 0
    boxes_path = out_dir / "boxes.json"
    ocr_path = out_dir / "ocr_text.json"
    try:
        with (
            boxes_path.open("w", encoding="utf-8") as boxes_file,
            ocr_path.open("w", encoding="utf-8") as ocr_file,
        ):
            boxes_file.write("[\n")
            ocr_file.write("[\n")
            for row, item, detections, category in tqdm(
                store.selected_entries(args.seed),
                total=sum(store.counts.values()),
                desc="Export annotations",
            ):
                record = make_output_record(row, item, detections, category, args, image_dir)
                if schema is None:
                    schema = build_export_schema(record, metadata_dtypes)
                    writer = pq.ParquetWriter(out_dir / "splits.parquet", schema)
                selected_urban += bool(row.get("urban_candidate", False))
                if selected_count:
                    boxes_file.write(",\n")
                    ocr_file.write(",\n")
                json.dump(item.to_dict(), boxes_file, ensure_ascii=False)
                json.dump(
                    {"image_id": str(row["id"]), "category": category, "detections": detections},
                    ocr_file,
                    ensure_ascii=False,
                )
                selected_count += 1
                batch.append(normalize_export_record(record, schema))
                if len(batch) >= batch_size:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch.clear()
            boxes_file.write("\n]\n")
            ocr_file.write("\n]\n")
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        if writer is None:
            pd.DataFrame().to_parquet(out_dir / "splits.parquet", index=False)
    finally:
        if writer is not None:
            writer.close()
    return selected_count, selected_urban, time.monotonic() - started


def reorder_for_shard_locality(frame, id_to_shard, window_size):
    """Reduce random ZIP reopenings while preserving randomized local windows."""
    if window_size <= 1:
        return frame
    shards = frame["id"].map(id_to_shard).to_numpy()
    ordering = np.arange(len(frame))
    for start in range(0, len(frame), window_size):
        end = min(start + window_size, len(frame))
        ordering[start:end] = ordering[start:end][np.argsort(shards[start:end], kind="stable")]
    return frame.iloc[ordering]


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
    return np.column_stack(
        (
            cos_latitude * np.cos(longitude),
            cos_latitude * np.sin(longitude),
            np.sin(latitude),
        )
    )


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
        with zipfile.ZipFile(archive) as source, source.open("cities15000.txt") as handle:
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

    city_xyz = coordinates_to_xyz(cities[["latitude", "longitude"]].to_numpy(dtype=np.float64))
    image_coords = frame[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    valid = np.isfinite(image_coords).all(axis=1)
    valid &= np.abs(np.nan_to_num(image_coords[:, 0])) <= 90
    valid &= np.abs(np.nan_to_num(image_coords[:, 1])) <= 180
    is_urban = np.zeros(len(frame), dtype=bool)
    tree = cKDTree(city_xyz)
    angular_radius = min(max_distance_km / EARTH_RADIUS_KM, np.pi)
    chord_radius = 2 * np.sin(angular_radius / 2)
    for indices in np.array_split(
        np.flatnonzero(valid), max(1, int(np.ceil(valid.sum() / 200_000)))
    ):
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
    urban = frame[frame["urban_candidate"]].sample(frac=1, random_state=seed)
    other = frame[~frame["urban_candidate"]].sample(frac=1, random_state=seed + 1)
    rng = np.random.default_rng(seed)
    urban_indices = urban.index.to_numpy()
    other_indices = other.index.to_numpy()
    urban_pos = 0
    other_pos = 0
    ordering = []
    while urban_pos < len(urban_indices) or other_pos < len(other_indices):
        choose_urban = rng.random() < urban_fraction
        if (choose_urban and urban_pos < len(urban_indices)) or (other_pos >= len(other_indices)):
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
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)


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
                "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 4),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 4),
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
        "throughput_images_per_second": round(measured_scanned / scan_seconds, 4)
        if scan_seconds > 0
        else None,
        "mean_image_load_seconds": round(metrics["load_seconds"] / metrics["load_count"], 6)
        if metrics["load_count"]
        else None,
        "mean_ocr_seconds": round(metrics["ocr_seconds"] / ocr_count, 6) if ocr_count else None,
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
    candidates,
    read_image,
    reader,
    with_text,
    without_text,
    confidence,
    seed,
    checkpoint_path=None,
    checkpoint_minutes=10,
    max_hours=None,
    resume=False,
    checkpoint_key=None,
    allow_quota_increase=False,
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
        stable_key = {key: value for key, value in checkpoint_key.items() if key not in quota_names}
        stored_stable_key = {
            key: value for key, value in stored_key.items() if key not in quota_names
        }
        if stable_key != stored_stable_key:
            raise ValueError("Checkpoint does not match this dataset or run settings")
        previous_quotas = {name: stored_key[name] for name in quota_names}
        requested_quotas = {name: checkpoint_key[name] for name in quota_names}
        if any(requested_quotas[name] < previous_quotas[name] for name in quota_names):
            raise ValueError("Quota decreases are not supported on resume")
        quotas_increased = any(
            requested_quotas[name] > previous_quotas[name] for name in quota_names
        )
        if quotas_increased and not allow_quota_increase:
            raise ValueError("Increasing quotas requires --allow-quota-increase with --resume")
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
            save_checkpoint(
                checkpoint_path,
                {
                    "version": 3,
                    "key": checkpoint_key,
                    "scanned": scanned,
                    "scanned_urban": scanned_urban,
                    "buckets": buckets,
                    "seen": seen,
                    "failures": failures,
                    "rng_state": rng.bit_generator.state,
                    "performance_metrics": metrics,
                },
            )
            metrics["checkpoint_seconds"] += time.monotonic() - checkpoint_started

    previous_handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        if hasattr(signal, "signal"):
            # Signal handlers are supported only in the main thread.
            with contextlib.suppress(ValueError):
                previous_handlers[signum] = signal.signal(signum, request_stop)
    try:
        with tqdm(candidates[scanned:], desc="OCR candidates", unit="img") as progress:
            progress.set_postfix_str(
                f"text={seen['text']}/{with_text}, no_text={seen['no_text']}/{without_text}"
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
                            image,
                            reader,
                            str(row["id"]),
                            confidence,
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
                    for detection, is_overlay in zip(detections, overlay_labels, strict=True):
                        detection["is_metatext"] = is_overlay
                        detection["region_type"] = "metatext" if is_overlay else "scene_text"
                    # Box.label remains "text" for compatibility with the shared
                    # interface; OCR region labels are saved in ocr_text.json.
                    # All OCR-positive images belong to the text quota,
                    # regardless of whether the regions are metatext.
                    category = "text" if item.boxes else "no_text"
                    seen[category] += 1
                    if quotas[category]:
                        reservoir_add(
                            buckets[category],
                            (row, item, detections, category),
                            seen[category],
                            quotas[category],
                            rng,
                        )
                scanned += 1
                scanned_urban += int(row.get("urban_candidate", False))
                metrics["profiled_scanned"] += 1
                progress.set_postfix_str(
                    f"text={seen['text']}/{with_text}, no_text={seen['no_text']}/{without_text}"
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
    selected_urban = sum(bool(row.get("urban_candidate", False)) for row, _, _, _ in selected)
    return selected, {
        "candidates_examined": scanned,
        "urban_candidates_examined": scanned_urban,
        "other_candidates_examined": scanned - scanned_urban,
        "urban_fraction_examined": round(scanned_urban / scanned, 6) if scanned else None,
        "selected_urban": selected_urban,
        "selected_other": len(selected) - selected_urban,
        "selected_urban_fraction": (round(selected_urban / len(selected), 6) if selected else None),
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


def export_shard_images(frame, split, shards, image_root):
    """
    Input:
        frame: Existing image manifest with IDs and destination paths.
        split: Official Hugging Face split containing source ZIP archives.
        shards: Source shard identifiers from the saved OCR statistics.
        image_root: Root directory containing the output image paths.
    Output:
        result: Counts and elapsed seconds for the image export.
    """
    started = time.monotonic()
    pending = {}
    skipped = 0

    for row in frame.to_dict("records"):
        image_id = str(row["id"])
        target = image_root / row["image_path"]
        if target.is_file():
            skipped += 1
            continue
        if image_id in pending:
            raise ValueError(f"Duplicate image ID in export manifest: {image_id}")
        pending[image_id] = target

    copied = 0
    cache_root = image_root / ".ocr_export_zip_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    with tqdm(
        total=len(frame),
        initial=skipped,
        desc="Export selected images",
        unit="img",
    ) as progress:
        for shard in shards:
            if not pending:
                break

            shard = str(shard)
            relative_zip = Path("images") / split / f"{shard}.zip"
            local_zip = image_root / relative_zip
            temporary_archive = not local_zip.is_file()

            if temporary_archive:
                print(f"Downloading source archive: {split}/{shard}.zip", flush=True)
                archive_path = Path(
                    hf_hub_download(
                        repo_id=C.HF_REPO_ID,
                        filename=relative_zip.as_posix(),
                        repo_type="dataset",
                        local_dir=cache_root,
                    )
                )
            else:
                archive_path = local_zip

            try:
                with zipfile.ZipFile(archive_path) as archive:
                    for member in archive.namelist():
                        if not member.lower().endswith(".jpg"):
                            continue
                        image_id = Path(member).stem
                        target = pending.get(image_id)
                        if target is None:
                            continue

                        target.parent.mkdir(parents=True, exist_ok=True)
                        temporary = target.with_name(f"{target.name}.tmp.{os.getpid()}")
                        try:
                            with (
                                archive.open(member) as source_file,
                                temporary.open("wb") as output_file,
                            ):
                                shutil.copyfileobj(source_file, output_file)
                            os.replace(temporary, target)
                        finally:
                            temporary.unlink(missing_ok=True)

                        pending.pop(image_id)
                        copied += 1
                        progress.update(1)
            finally:
                # Keep pre-existing source archives; remove only export cache files.
                if temporary_archive and archive_path.is_file():
                    archive_path.unlink()

    if pending:
        raise FileNotFoundError(
            f"Could not locate {len(pending)} selected images in source shards; "
            f"first missing IDs: {list(pending)[:5]}"
        )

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
        raise FileNotFoundError(f"Missing manifest or stats in {out_dir}; run OCR sampling first")

    frame = pd.read_parquet(manifest_path)
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    source = stats["source"]
    if source == "sample":
        if "source_image_path" not in frame.columns:
            raise ValueError("Sample-based export requires source_image_path in the manifest")

        def read_bytes(row):
            """
            Input:
                row: Image manifest record containing a local source path.
            Output:
                image_bytes: Contents of the source image.
            """
            return (C.OSV5M / row["source_image_path"]).read_bytes()

        result = export_selected_images(frame, read_bytes, C.OSV5M)
    elif source == "shards":
        split = "test" if stats["split"] == "test" else "train"
        result = export_shard_images(frame, split, stats["shards"], C.OSV5M)
    else:
        raise ValueError(f"Unsupported source in stats.json: {source}")

    print(json.dumps(result, indent=2))


def main():
    main_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-text", type=int, default=None)
    parser.add_argument("--without-text", type=int, default=None)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="train",
        help="Source dataset split; val uses train shard pool, like make_sample",
    )
    parser.add_argument(
        "--source",
        choices=("shards", "sample"),
        default="shards",
        help="Randomize whole shard pool (default) or the existing shared sample",
    )
    parser.add_argument("--shards", nargs="+", default=list(C.SHARDS))
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--confidence", type=float, default=0.3)
    parser.add_argument(
        "--vertical-margin",
        type=float,
        default=0.10,
        help="Top/bottom edge fraction for metatext (default: 0.10)",
    )
    parser.add_argument(
        "--urban-fraction",
        type=float,
        default=0.0,
        help="Fraction of OCR candidates to draw from urban locations "
        "(default: 0, original uniform sampling)",
    )
    parser.add_argument("--min-city-population", type=int, default=100_000)
    parser.add_argument("--max-city-distance-km", type=float, default=5.0)
    parser.add_argument(
        "--cities-path", type=Path, default=C.INPUT_DIR / "geonames" / "cities15000.txt"
    )
    parser.add_argument(
        "--shard-locality-window",
        type=int,
        default=10_000,
        help="Group candidates by shard within randomized windows of this size "
        "to reduce ZIP reopening (default: 10000; 0 disables)",
    )
    parser.add_argument("--gpu", action="store_true", help="Use GPU for EasyOCR if available")
    parser.add_argument(
        "--output-name",
        default="ocr_balanced",
        help="Subfolder name under output/ and input/osv5m/images/",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="Stop OCR scanning after this many hours and save partial output",
    )
    parser.add_argument(
        "--checkpoint-minutes",
        type=float,
        default=10,
        help="Save restart-safe progress at this interval (default: 10)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue from a previously saved checkpoint"
    )
    parser.add_argument(
        "--allow-quota-increase",
        action="store_true",
        help="Permit larger category quotas on resume; earlier discarded "
        "OCR candidates are not replayed",
    )
    parser.add_argument(
        "--download-images",
        action="store_true",
        help="Copy selected images after saving annotations (default: off)",
    )
    parser.add_argument(
        "--export-images-only",
        action="store_true",
        help="Copy selected images using existing splits.parquet; skip OCR",
    )
    args = parser.parse_args()
    if args.allow_quota_increase and not args.resume:
        parser.error("--allow-quota-increase requires --resume")
    if not args.export_images_only and (args.with_text is None or args.without_text is None):
        parser.error("--with-text and --without-text are required for OCR scanning")
    if not args.export_images_only and (
        min(args.with_text, args.without_text) < 0 or not (args.with_text + args.without_text)
    ):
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
    if (
        not args.output_name
        or Path(args.output_name).name != args.output_name
        or args.output_name in (".", "..", "sample")
    ):
        parser.error("--output-name must be a safe single directory name other than 'sample'")

    if args.shard_locality_window < 0:
        parser.error("--shard-locality-window must be nonnegative")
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
            # Index each archive, then immediately close it; only the active
            # archives used for image reads remain open in a bounded cache.
            id_to_shard = {}
            for shard in args.shards:
                zf, names = list_shard(official_split, shard)
                try:
                    for image_id in names:
                        id_to_shard[str(image_id)] = shard
                finally:
                    zf.close()
            if not id_to_shard:
                parser.error("No images found in selected shards")
            frame = metadata_rows(official_split, set(id_to_shard), tuple(args.shards))
            frame = frame[frame.id.isin(id_to_shard)].drop_duplicates(subset="id").copy()

            if args.split == "train" and C.SPLITS_PATH.exists():
                shared = load_splits()
                holdout = shared[shared.split.isin(("val", "test"))]
                frame = frame[~frame.sequence.isin(holdout.sequence)]

            shard_reader = BoundedShardReader(official_split, max_open=2)

            def read_bytes(row):
                image_id = str(row["id"])
                return shard_reader.read(id_to_shard[image_id], image_id)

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
        if args.source == "shards" and args.shard_locality_window > 1:
            frame = reorder_for_shard_locality(frame, id_to_shard, args.shard_locality_window)
        candidates = frame.to_dict("records")

        def read_image(row):
            with Image.open(BytesIO(read_bytes(row))) as src:
                return np.asarray(src.convert("RGB"))

        out_dir = C.OUTPUT_DIR / args.output_name / args.split
        out_dir.mkdir(parents=True, exist_ok=True)
        database_path = out_dir / "sampling_state.sqlite3"
        legacy_checkpoint = out_dir / "sampling_checkpoint.pkl"
        if legacy_checkpoint.exists():
            parser.error(
                "Legacy pickle checkpoint detected. The disk-backed sampler cannot "
                "resume it. Use a new --output-name to start a fresh run."
            )
        if database_path.exists() and not args.resume:
            parser.error(
                f"Sampling database already exists at {database_path}; "
                "use --resume or choose a new --output-name"
            )
        candidate_hasher = hashlib.sha256()
        for row in candidates:
            candidate_hasher.update(str(row["id"]).encode("utf-8"))
            candidate_hasher.update(b"\n")
        candidate_digest = candidate_hasher.hexdigest()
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
            "shard_locality_window": (
                args.shard_locality_window if args.source == "shards" else None
            ),
            "min_city_population": (args.min_city_population if args.urban_fraction else None),
            "max_city_distance_km": (args.max_city_distance_km if args.urban_fraction else None),
        }
        reader_started = time.monotonic()
        ocr_reader = easyocr.Reader(["en"], gpu=args.gpu)
        reader_seconds = time.monotonic() - reader_started
        store, stats = collect_balanced_disk(
            candidates,
            read_image,
            ocr_reader,
            args.with_text,
            args.without_text,
            args.confidence,
            args.seed,
            database_path=database_path,
            checkpoint_key=checkpoint_key,
            checkpoint_minutes=args.checkpoint_minutes,
            max_hours=args.max_hours,
            resume=args.resume,
            allow_quota_increase=args.allow_quota_increase,
            vertical_margin=args.vertical_margin,
        )
        image_dir = C.OSV5M / "images" / args.output_name / args.split
        export_started = time.monotonic()
        try:
            count, selected_urban, export_seconds = export_disk_results(
                store,
                args,
                out_dir,
                image_dir,
                metadata_dtypes=frame.dtypes.to_dict(),
            )
        finally:
            store.close()
        stats["selected_urban"] = selected_urban
        stats["selected_other"] = count - selected_urban
        stats["selected_urban_fraction"] = round(selected_urban / count, 6) if count else None
        stats["performance"].update(
            {
                "ocr_reader_initialization_seconds": round(reader_seconds, 3),
                "export_seconds": round(export_seconds, 3),
                "peak_ram_gb": round(peak_ram_gb(), 4),
                "gpu_memory": gpu_memory_gb(),
            }
        )
        stats.update(
            {
                "split": args.split,
                "source": args.source,
                "shards": args.shards,
                "seed": args.seed,
                "confidence_threshold": args.confidence,
                "vertical_margin": args.vertical_margin,
                "candidate_pool_size": len(candidates),
                "urban_sampling": {
                    "requested_fraction": args.urban_fraction,
                    "min_city_population": args.min_city_population,
                    "max_city_distance_km": args.max_city_distance_km,
                },
            }
        )
        stats["performance"]["invocation_elapsed_seconds"] = round(
            time.monotonic() - main_started, 3
        )
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
        if args.download_images:
            export_images_only(args)
        print(json.dumps(stats, indent=2))
        print("->", out_dir)
        if not stats["targets_met"]:
            print(
                f"WARNING: targets incomplete ({stats['stop_reason']}); "
                "partial results saved; use --resume to continue if candidates remain"
            )
    finally:
        if "shard_reader" in locals():
            shard_reader.close()
        for zf in zips:
            zf.close()


if __name__ == "__main__":
    main()
