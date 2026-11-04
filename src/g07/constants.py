"""Project constants: plain values only, no side effects."""

import os
from pathlib import Path

SEED = 42

# Paths. Data lives in input/ (override with the INPUT_DIR env var), generated files in output/.
ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = Path(os.environ.get("INPUT_DIR", ROOT / "input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", ROOT / "output"))
OSV5M = INPUT_DIR / "osv5m"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Hugging Face dataset
HF_REPO_ID = "osv5m/osv5m"

# path prefix for HfFileSystem
HF_ROOT = f"datasets/{HF_REPO_ID}"

# Embeddings and fixed splits (98 train shards and 5 test shards of ~50k images each)
SHARD_DIR = OUTPUT_DIR / "embeddings" / "shards"  # one .npz per shard: ids + float16 embeddings
SHARD_SPLITS_PATH = OUTPUT_DIR / "embeddings" / "splits.parquet"  # id -> split, rank, labels

# Split sizes, fixed once by scripts/data/make_splits.py
N_VAL_FIXED = 20_000  # val size, taken as whole sequences, so the real size is only close to this
# train images closer than this to any val image are dropped (as OSV-5M does for test)
VAL_GAP_KM = 1.0

# What the loader and the runs use. "rank < N" always selects the same first N images of a split.
N_TEST_SMALL = 10_000  # test images load_embedding_set loads by default (the full test: 210k)
N_EVAL = 2_000  # val and test images to be scored on, some metrices are expensive (NLL)
TRAIN_SIZES = (  # nested train sizes for the data scaling study: each set contains the smaller ones
    50_000,
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_000_000,
    4_000_000,
)

# CLIP normalization: applied inside GeoEncoder, never in the image transforms
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
BATCH_SIZE = 64
