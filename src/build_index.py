import json
import sys
from PIL import Image

import config
from embedder import PLIPEmbedder
from vector_db import VectorDatabase


def build(split="train", batch_size=32, max_images=None):
    with open(config.description_bank_path(split)) as f:
        records = json.load(f)

    if max_images:
        records = records[:max_images]

    print(f"Building index for {len(records)} images (split='{split}') ...")

    embedder = PLIPEmbedder()
    image_db = VectorDatabase(config.EMBED_DIM)
    text_db = VectorDatabase(config.EMBED_DIM)

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]

        images = [
            Image.open(r["image_path"]).convert("RGB")
            for r in batch
        ]

        image_vecs = embedder.encode_images(images)
        text_vecs = embedder.encode_texts(
            [r["description"] for r in batch]
        )

        metas = [{
            "image_id": r["image_id"],
            "image_path": r["image_path"],
            "description": r["description"],
            "qa_pairs": r["qa_pairs"],
            "split": r["split"],
        } for r in batch]

        image_db.add_batch(image_vecs, metas)
        text_db.add_batch(text_vecs, metas)

        print(
            f"  embedded "
            f"{min(start + batch_size, len(records))}/{len(records)}"
        )

    image_db.save(config.DB_DIR / "image_db.pkl")
    text_db.save(config.DB_DIR / "text_db.pkl")

    print(
        f"\nSaved image_db ({len(image_db)} vectors) "
        f"and text_db ({len(text_db)} vectors)."
    )

    probe = image_db.vectors[0]

    print(
        "\nSanity search "
        "(query = first stored image; should rank itself #1):"
    )

    for rank, (idx, score, meta) in enumerate(
        image_db.search(probe, k=3), 1
    ):
        print(
            f"  #{rank} sim={score:.3f} "
            f"id={meta['image_id']} "
            f"{meta['description'][:70]}..."
        )

    return image_db, text_db


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    build(split="train", max_images=limit)
    