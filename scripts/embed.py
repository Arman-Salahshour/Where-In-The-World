"""Embed the sample with frozen GeoCLIP -> output/embeddings/geoclip.npz (+ geoclip.json).

python src/embed.py --batch-size 64
"""

import argparse

import g07.constants as C
from g07.data.encoder import check_preprocessing, embed_sample, load_geo_encoder, save_embeddings
from g07.data.osv5m import load_splits


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    args = parser.parse_args()

    splits = load_splits()
    encoder = load_geo_encoder()
    first = splits.image_path.iloc[0]
    if "::" not in first:  # the check opens a plain file, large samples live inside zips
        sim = check_preprocessing(encoder, C.OSV5M / first)
        assert sim > 0.99, f"preprocessing does not match GeoCLIP (cosine {sim:.4f})"

    emb, info = embed_sample(encoder, splits, args.batch_size)
    save_embeddings(emb, info)
    for s, sec in info["seconds_per_image"].items():
        print(f"{s}: {info['n'][s]} images, {sec * 1000:.1f} ms/image on {info['device']}")
    print("->", C.EMBEDDINGS_PATH)


if __name__ == "__main__":
    main()
