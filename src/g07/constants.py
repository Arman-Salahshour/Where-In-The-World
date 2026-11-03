"""Project constants: plain values only, no side effects."""

import os
from pathlib import Path

SEED = 42

# Paths. Data lives in input/ (override with the INPUT_DIR env var), generated files in output/.
ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = Path(os.environ.get("INPUT_DIR", ROOT / "input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", ROOT / "output"))
OSV5M = INPUT_DIR / "osv5m"
SAMPLE_DIR = OSV5M / "images" / "sample"
SPLITS_PATH = SAMPLE_DIR / "splits.parquet"
EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings" / "geoclip.npz"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Hugging Face dataset
HF_REPO_ID = "osv5m/osv5m"

# path prefix for HfFileSystem
HF_ROOT = f"datasets/{HF_REPO_ID}"

# Sample size. `make` uses this tiny default; a shard holds ~50k images.
N_TRAIN = 100
N_VAL = 25
N_TEST = 25
SHARDS = ("00",)

# Fixed evaluation sets and train sizes
SHARD_DIR = OUTPUT_DIR / "embeddings" / "shards"
SHARD_SPLITS_PATH = OUTPUT_DIR / "embeddings" / "splits.parquet"
N_TRAIN_SHARDS = 98
N_TEST_SHARDS = 5
N_VAL_FIXED = 20_000
N_TEST_SMALL = 10_000  # expensive metrics (exact NLL) run on this subset
VAL_GAP_KM = 1.0
TRAIN_SIZES = (50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 4_000_000)

# CLIP normalization: applied inside GeoEncoder, never in the image transforms
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
BATCH_SIZE = 64
