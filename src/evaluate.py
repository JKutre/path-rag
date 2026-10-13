import sys
import json
import random
import string
import re
from collections import Counter

import numpy as np
import pandas as pd

import config
from retrieve import Retriever
from rag import answer_with_rag
from baseline import answer_baseline


def normalize(s):
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return 1.0 if normalize(pred) == normalize(gold) else 0.0


def token_f1(pred, gold):
    p = normalize(pred).split()
    g = normalize(gold).split()

    if not p or not g:
        return float(p == g)

    same = sum((Counter(p) & Counter(g)).values())

    if same == 0:
        return 0.0

    precision = same / len(p)
    recall = same / len(g)

    return 2 * precision * recall / (precision + recall)


def contains(pred, gold):
    g = normalize(gold)

    if not g:
        return 0.0

    return 1.0 if g in normalize(pred) else 0.0


def is_yesno(gold):
    return normalize(gold) in {"yes", "no"}


def yesno_pred(pred):
    tokens = normalize(pred).split()

    if "yes" in tokens and "no" not in tokens:
        return "yes"

    if "no" in tokens and "yes" not in tokens:
        return "no"

    return None


def retrieval_hit(gold, candidates):
    g = normalize(gold)

    for candidate in candidates:
        for qa in candidate["qa_pairs"]:
            if g and g in normalize(qa["answer"]):
                return True

    return False


def load_eval_sample(n, seed):
    from PIL import Image

    with open(config.description_bank_path("test")) as f:
        records = json.load(f)

    pairs = []

    for record in records:
        for qa in record["qa_pairs"]:
            pairs.append({
                "image_path": record["image_path"],
                "question": qa["question"],
                "gold": qa["answer"]
            })

    random.Random(seed).shuffle(pairs)
    pairs = pairs[:n]

    image_cache = {}

    for pair in pairs:
        image_path = pair["image_path"]

        if image_path not in image_cache:
            image_cache[image_path] = Image.open(
                image_path
            ).convert("RGB")

        pair["image"] = image_cache[image_path]

    print(f"Evaluation sample: {len(pairs)} questions.")

    return pairs


def run_baseline(sample):
    rows = []

    for i, example in enumerate(sample, 1):
        answer = answer_baseline(example["question"])

        rows.append({
            "answer": answer,
            "top1": None,
            "hit": None
        })

        if i % 20 == 0:
            print(f"  baseline {i}/{len(sample)}")

    return rows


def run_rag(sample, retriever, alpha, k):
    rows = []

    for i, example in enumerate(sample, 1):
        output = answer_with_rag(
            retriever,
            example["image"],
            example["question"],
            k=k,
            alpha=alpha,
            gate_threshold=-1.0
        )

        candidates = output["retrieval"]["candidates"]

        rows.append({
            "answer": output["answer"],
            "top1": output["retrieval"]["top1_similarity"],
            "hit": retrieval_hit(
                example["gold"],
                candidates
            )
        })

        if i % 20 == 0:
            print(
                f"  rag(alpha={alpha},k={k}) "
                f"{i}/{len(sample)}"
            )

    return rows


def score(sample, rows, name):
    em_total = 0.0
    f1_total = 0.0
    contains_total = 0.0

    yesno_total = 0
    yesno_correct = 0

    open_total = 0
    open_correct = 0

    hits = []

    for example, row in zip(sample, rows):
        prediction = row["answer"]
        gold = example["gold"]

        em_total += exact_match(prediction, gold)
        f1_total += token_f1(prediction, gold)
        contains_total += contains(prediction, gold)

        if is_yesno(gold):
            yesno_total += 1

            if yesno_pred(prediction) == normalize(gold):
                yesno_correct += 1

        else:
            open_total += 1
            open_correct += exact_match(prediction, gold)

        if row["hit"] is not None:
            hits.append(row["hit"])

    n = len(sample)

    summary = {
        "System": name,
        "EM": round(em_total / n, 3),
        "F1": round(f1_total / n, 3),
        "Contains": round(contains_total / n, 3),
        "YesNo_Acc": (
            round(yesno_correct / yesno_total, 3)
            if yesno_total
            else None
        ),
        "OpenEnded_EM": (
            round(open_correct / open_total, 3)
            if open_total
            else None
        ),
        "RetrievalHit": (
            round(sum(hits) / len(hits), 3)
            if hits
            else None
        )
    }

    if config.USE_BERTSCORE:
        from bert_score import score as bert_score

        predictions = [
            row["answer"]
            for row in rows
        ]

        gold_answers = [
            example["gold"]
            for example in sample
        ]

        _, _, f_scores = bert_score(
            predictions,
            gold_answers,
            lang="en",
            verbose=False
        )

        summary["BERTScore"] = round(
            float(f_scores.mean()),
            3
        )

    return summary


def gate_thresholds_from_data(fusion_rows, n=9):
    similarities = [
        row["top1"]
        for row in fusion_rows
    ]

    percentiles = np.linspace(
        10,
        95,
        n
    )

    thresholds = [
        round(
            float(np.percentile(similarities, q)),
            3
        )
        for q in percentiles
    ]

    return sorted(set(thresholds))


def selective_curve(sample, fusion_rows, thresholds):
    curve = []

    for threshold in thresholds:
        answered = [
            i
            for i in range(len(sample))
            if fusion_rows[i]["top1"] >= threshold
        ]

        if not answered:
            continue

        f1 = sum(
            token_f1(
                fusion_rows[i]["answer"],
                sample[i]["gold"]
            )
            for i in answered
        ) / len(answered)

        em = sum(
            exact_match(
                fusion_rows[i]["answer"],
                sample[i]["gold"]
            )
            for i in answered
        ) / len(answered)

        curve.append({
            "threshold": threshold,
            "coverage": round(
                len(answered) / len(sample),
                3
            ),
            "F1_on_answered": round(
                f1,
                3
            ),
            "EM_on_answered": round(
                em,
                3
            )
        })

    return curve


def plot_curve(curve):
    import matplotlib.pyplot as plt

    coverage = [
        row["coverage"]
        for row in curve
    ]

    f1 = [
        row["F1_on_answered"]
        for row in curve
    ]

    plt.figure()

    plt.plot(
        coverage,
        f1,
        marker="o"
    )

    plt.xlabel("Coverage")
    plt.ylabel("F1 on answered questions")
    plt.title("Confidence gating: accuracy vs coverage")
    plt.grid(True)

    output_path = (
        config.RESULTS_DIR /
        "coverage_accuracy.png"
    )

    plt.savefig(
        output_path,
        bbox_inches="tight"
    )

    plt.close()

    print(f"  saved {output_path}")


def sweep_alpha(sample, retriever, alphas, k):
    results = []

    for alpha in alphas:
        rows = run_rag(
            sample,
            retriever,
            alpha,
            k
        )

        result = score(
            sample,
            rows,
            f"alpha={alpha}"
        )

        result["alpha"] = alpha
        results.append(result)

    return results


def sweep_k(sample, retriever, ks, alpha):
    results = []

    for k in ks:
        rows = run_rag(
            sample,
            retriever,
            alpha,
            k
        )

        result = score(
            sample,
            rows,
            f"k={k}"
        )

        result["k"] = k
        results.append(result)

    return results


def main(run_sweeps=False):
    sample = load_eval_sample(
        config.EVAL_SAMPLE_SIZE,
        config.EVAL_SEED
    )

    retriever = Retriever()

    print("\nRunning B0 (baseline)...")

    baseline_rows = run_baseline(
        sample
    )

    print("Running B1 (image-only RAG)...")

    image_rows = run_rag(
        sample,
        retriever,
        1.0,
        config.TOP_K
    )

    print("Running N1 (fusion RAG)...")

    fusion_rows = run_rag(
        sample,
        retriever,
        config.FUSION_ALPHA,
        config.TOP_K
    )

    summary = pd.DataFrame([
        score(
            sample,
            baseline_rows,
            "B0 baseline (no retrieval)"
        ),
        score(
            sample,
            image_rows,
            "B1 image-only RAG"
        ),
        score(
            sample,
            fusion_rows,
            "N1 fusion RAG"
        )
    ])

    print("\n=== RESULTS LADDER ===")

    print(
        summary.to_string(
            index=False
        )
    )

    summary.to_csv(
        config.RESULTS_DIR /
        "summary.csv",
        index=False
    )

    per_question = []

    for i, example in enumerate(sample):
        per_question.append({
            "question": example["question"],
            "gold": example["gold"],
            "B0": baseline_rows[i]["answer"],
            "B1": image_rows[i]["answer"],
            "N1": fusion_rows[i]["answer"],
            "N1_top1": round(
                fusion_rows[i]["top1"],
                3
            ),
            "N1_hit": fusion_rows[i]["hit"]
        })

    pd.DataFrame(
        per_question
    ).to_csv(
        config.RESULTS_DIR /
        "per_question.csv",
        index=False
    )

    thresholds = gate_thresholds_from_data(
        fusion_rows
    )

    curve = selective_curve(
        sample,
        fusion_rows,
        thresholds
    )

    curve_df = pd.DataFrame(
        curve
    )

    curve_df.to_csv(
        config.RESULTS_DIR /
        "coverage_accuracy.csv",
        index=False
    )

    print("\n=== SELECTIVE ANSWERING ===")

    print(
        curve_df.to_string(
            index=False
        )
    )

    plot_curve(
        curve
    )

    if run_sweeps:
        print("\n=== ALPHA SWEEP ===")

        alpha_results = pd.DataFrame(
            sweep_alpha(
                sample,
                retriever,
                [0.0, 0.3, 0.5, 0.7, 1.0],
                config.TOP_K
            )
        )

        print(
            alpha_results.to_string(
                index=False
            )
        )

        alpha_results.to_csv(
            config.RESULTS_DIR /
            "sweep_alpha.csv",
            index=False
        )

        print("\n=== K SWEEP ===")

        k_results = pd.DataFrame(
            sweep_k(
                sample,
                retriever,
                [1, 3, 5, 10],
                config.FUSION_ALPHA
            )
        )

        print(
            k_results.to_string(
                index=False
            )
        )

        k_results.to_csv(
            config.RESULTS_DIR /
            "sweep_k.csv",
            index=False
        )

    print(
        f"\nAll results saved in "
        f"{config.RESULTS_DIR}"
    )


if __name__ == "__main__":
    run_sweeps = (
        len(sys.argv) > 1
        and sys.argv[1] == "sweeps"
    )

    main(
        run_sweeps=run_sweeps
    )