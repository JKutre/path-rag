
import config
from retrieve import Retriever
from llm import chat
from baseline import answer_baseline

SYSTEM = ("You are a careful pathology assistant. Answer using the retrieved "
          "evidence from similar pathology images below. If the question can be "
          "answered yes or no, you MUST answer exactly 'yes' or 'no'. Otherwise give "
          "a short phrase. Only say 'unsure' if there is truly no relevant evidence.")


def build_prompt(question, candidates):
    """Turn retrieved descriptions into the context block for the LLM.
    Note: we pass the TEXT, never the vectors."""
    lines = [
        f"[{i}] (similarity {c['similarity']:.2f}) {c['description']}"
        for i, c in enumerate(candidates, 1)
    ]
    context = "\n".join(lines)

    return (
        f"Retrieved evidence from similar pathology images:\n"
        f"{context}\n\n"
        f"Question: {question}\n"
        f"Answer using only the evidence above."
    )


def answer_with_rag(
    retriever,
    image,
    question,
    k=config.TOP_K,
    alpha=config.FUSION_ALPHA,
    gate_threshold=config.GATE_THRESHOLD,
):
    r = retriever.retrieve(
        image,
        question,
        k,
        alpha,
        gate_threshold,
    )

    if not r["confident"]:
        answer = answer_baseline(question)
        return {
            "answer": answer,
            "used_retrieval": False,
            "retrieval": r,
        }

    prompt = build_prompt(question, r["candidates"])
    answer = chat(SYSTEM, prompt)

    return {
        "answer": answer,
        "used_retrieval": True,
        "retrieval": r,
    }


if __name__ == "__main__":
    import json
    import random
    from PIL import Image

    with open(config.description_bank_path("test")) as f:
        test = json.load(f)

    rec = random.choice([r for r in test if r["qa_pairs"]])
    qa = rec["qa_pairs"][0]

    question = qa["question"]
    gold = qa["answer"]
    image = Image.open(rec["image_path"]).convert("RGB")

    retriever = Retriever()

    print("QUESTION:", question)
    print("GOLD:    ", gold)
    print("\nBASELINE (no retrieval):\n  ", answer_baseline(question))

    out = answer_with_rag(retriever, image, question)

    print(
        f"\nRAG (used_retrieval={out['used_retrieval']}, "
        f"top1_sim={out['retrieval']['top1_similarity']:.3f}):\n  ",
        out["answer"],
    )

    print("\nRetrieved evidence:")
    for c in out["retrieval"]["candidates"]:
        print(f"   sim={c['similarity']:.3f}  {c['description'][:80]}")