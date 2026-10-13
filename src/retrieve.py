
import numpy as np
import config
from embedder import PLIPEmbedder
from vector_db import VectorDatabase


class Retriever:
    def __init__(self, embedder=None):
        self.embedder = embedder or PLIPEmbedder()
        self.image_db = VectorDatabase.load(
            config.DB_DIR / "image_db.pkl"
        )
        print(
            f"Retriever ready: {len(self.image_db)} images in the index."
        )

    def _fuse(self, image_emb, question_emb, alpha):
        """Combine image and question vectors into one query, then normalize."""
        if question_emb is None:
            query = image_emb
        else:
            query = (
                alpha * image_emb
                + (1.0 - alpha) * question_emb
            )

        return query / max(np.linalg.norm(query), 1e-8)

    def retrieve(
        self,
        image,
        question=None,
        k=config.TOP_K,
        alpha=config.FUSION_ALPHA,
        gate_threshold=config.GATE_THRESHOLD,
    ):
        image_emb = self.embedder.encode_image(image)
        question_emb = (
            self.embedder.encode_text(question)
            if question
            else None
        )

        query = self._fuse(image_emb, question_emb, alpha)
        results = self.image_db.search(query, k=k)

        top1 = results[0][1] if results else 0.0
        confident = top1 >= gate_threshold

        return {
            "confident": confident,
            "top1_similarity": top1,
            "candidates": [
                {
                    "image_id": m["image_id"],
                    "similarity": s,
                    "description": m["description"],
                    "qa_pairs": m["qa_pairs"],
                    "image_path": m["image_path"],
                }
                for (_, s, m) in results
            ],
        }


if __name__ == "__main__":
    import json
    import random
    from PIL import Image

    with open(config.description_bank_path("test")) as f:
        test = json.load(f)

    rec = random.choice(
        [r for r in test if r["qa_pairs"]]
    )

    img = Image.open(rec["image_path"]).convert("RGB")

    out = Retriever().retrieve(
        img,
        rec["qa_pairs"][0]["question"],
    )

    print(
        f"query image {rec['image_id']}, "
        f"confident={out['confident']}, "
        f"top1={out['top1_similarity']:.3f}"
    )

    for c in out["candidates"]:
        print(
            f"  sim={c['similarity']:.3f}  "
            f"{c['description'][:70]}"
        )