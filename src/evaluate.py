"""Task 5: Evaluation on the WIC test set and Most-Frequent-Tag (MFT) baseline comparison."""

from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.hmm import HMMModel
from src.preprocess import load_sentence_jsonl
from src.viterbi import viterbi_decode


def train_mft_baseline(
    train_sentences: list[tuple[list[str], list[str]]],
    model: HMMModel,
) -> tuple[dict[str, str], str]:
    """Build Most-Frequent-Tag baseline: each known word gets its most frequent training tag;
    unknown words get the most frequent training tag overall.
    """
    word_tag_counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    overall_tag_counts: collections.Counter[str] = collections.Counter()

    for words, tags in train_sentences:
        mapped_words, is_unk = model.encode_words(words)
        for mw, unk, t in zip(mapped_words, is_unk, tags):
            overall_tag_counts[t] += 1
            if not unk:
                word_tag_counts[mw][t] += 1

    most_freq_overall = overall_tag_counts.most_common(1)[0][0]
    mft_map = {w: cnts.most_common(1)[0][0] for w, cnts in word_tag_counts.items()}
    return mft_map, most_freq_overall


def run_evaluation(
    model_dir: str | Path = "models",
    processed_dir: str | Path = "data/processed",
    outputs_dir: str | Path = "outputs",
) -> dict:
    processed_dir = Path(processed_dir)
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    model = HMMModel.load(model_dir)
    train_sents = load_sentence_jsonl(processed_dir / "wic_train.jsonl")
    test_sents = load_sentence_jsonl(processed_dir / "wic_test.jsonl")

    # 1. HMM + Viterbi evaluation on WIC test set
    gold_all: list[str] = []
    pred_hmm: list[str] = []
    is_unk_all: list[bool] = []
    test_predictions: list[dict] = []

    known_correct = 0
    known_total = 0
    unk_correct = 0
    unk_total = 0

    for sid, (words, gold_tags) in enumerate(test_sents, start=1):
        mapped_words, is_unk = model.encode_words(words)
        pred_tags, log_prob, _ = viterbi_decode(
            mapped_words,
            model.tags,
            model.word_to_idx,
            model.unk_idx,
            model.log_pi,
            model.log_A,
            model.log_B,
        )
        test_predictions.append(
            {
                "sentence_id": sid,
                "words": words,
                "gold_tags": gold_tags,
                "pred_tags": pred_tags,
                "is_unk": is_unk,
            }
        )
        for g, p, u in zip(gold_tags, pred_tags, is_unk):
            gold_all.append(g)
            pred_hmm.append(p)
            is_unk_all.append(u)
            if u:
                unk_total += 1
                if g == p:
                    unk_correct += 1
            else:
                known_total += 1
                if g == p:
                    known_correct += 1

    # Save sentence-level test predictions for error analysis
    with open(outputs_dir / "wic_test_predictions.jsonl", "w", encoding="utf-8") as f:
        for rec in test_predictions:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_tokens = len(gold_all)
    overall_acc = (known_correct + unk_correct) / total_tokens
    known_acc = known_correct / known_total if known_total else 0.0
    unk_acc = unk_correct / unk_total if unk_total else 0.0

    # Per-tag P, R, F1
    labels = model.tags
    prec, rec, f1, supp = precision_recall_fscore_support(
        gold_all, pred_hmm, labels=labels, zero_division=0
    )
    macro_f1 = float(f1_score(gold_all, pred_hmm, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(gold_all, pred_hmm, labels=labels, average="weighted", zero_division=0))

    per_tag_rows = []
    for t, p, r, f1_v, s in zip(labels, prec, rec, f1, supp):
        per_tag_rows.append(
            {
                "Tag": t,
                "Support": int(s),
                "Precision": round(float(p), 4),
                "Recall": round(float(r), 4),
                "F1": round(float(f1_v), 4),
            }
        )
    per_tag_rows.sort(key=lambda x: (-x["Support"], x["Tag"]))

    with open(outputs_dir / "wic_per_tag_metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Tag", "Support", "Precision", "Recall", "F1"])
        writer.writeheader()
        writer.writerows(per_tag_rows)

    # Confusion matrix (tags x tags, raw counts and row-normalised)
    cm_counts = confusion_matrix(gold_all, pred_hmm, labels=labels)
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_counts.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_counts, dtype=np.float64),
        where=row_sums != 0,
    )

    with open(outputs_dir / "wic_confusion_matrix_counts.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Gold \\ Pred"] + labels)
        for i, t in enumerate(labels):
            writer.writerow([t] + [int(x) for x in cm_counts[i]])

    with open(outputs_dir / "wic_confusion_matrix_norm.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Gold \\ Pred"] + labels)
        for i, t in enumerate(labels):
            writer.writerow([t] + [f"{x:.4f}" for x in cm_norm[i]])

    # Plot row-normalised confusion matrix heatmap
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        cm_norm,
        xticklabels=labels,
        yticklabels=labels,
        cmap="Blues",
        ax=ax,
        cbar_kws={"label": "Row-normalised proportion"},
    )
    ax.set_title("WIC Test Set Confusion Matrix (Row-Normalised, HMM + Viterbi)", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Tag")
    ax.set_ylabel("Gold Tag")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(outputs_dir / "wic_confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Top 5 most frequent confusions (off-diagonal)
    confusions = []
    for i, gold_t in enumerate(labels):
        for j, pred_t in enumerate(labels):
            if i != j and cm_counts[i, j] > 0:
                confusions.append(
                    {
                        "Gold Tag": gold_t,
                        "Predicted Tag": pred_t,
                        "Count": int(cm_counts[i, j]),
                        "Share of Gold Tag (%)": round(100.0 * cm_norm[i, j], 2),
                    }
                )
    confusions.sort(key=lambda x: -x["Count"])
    top5_confusions = confusions[:5]
    with open(outputs_dir / "wic_top5_confusions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Gold Tag", "Predicted Tag", "Count", "Share of Gold Tag (%)"]
        )
        writer.writeheader()
        writer.writerows(top5_confusions)

    # 2. Most-Frequent-Tag (MFT) Baseline
    mft_map, mft_default = train_mft_baseline(train_sents, model)
    pred_mft: list[str] = []
    mft_known_correct = 0
    mft_unk_correct = 0

    for words, gold_tags in test_sents:
        mapped_words, is_unk = model.encode_words(words)
        for mw, unk, g in zip(mapped_words, is_unk, gold_tags):
            if not unk:
                p = mft_map[mw]
                if p == g:
                    mft_known_correct += 1
            else:
                p = mft_default
                if p == g:
                    mft_unk_correct += 1
            pred_mft.append(p)

    mft_acc = (mft_known_correct + mft_unk_correct) / total_tokens
    mft_known_acc = mft_known_correct / known_total if known_total else 0.0
    mft_unk_acc = mft_unk_correct / unk_total if unk_total else 0.0
    mft_macro_f1 = float(f1_score(gold_all, pred_mft, labels=labels, average="macro", zero_division=0))
    mft_weighted_f1 = float(f1_score(gold_all, pred_mft, labels=labels, average="weighted", zero_division=0))

    baseline_rows = [
        {
            "System": "Most-Frequent-Tag (MFT) Baseline",
            "Overall Accuracy (%)": round(100.0 * mft_acc, 3),
            "Known Accuracy (%)": round(100.0 * mft_known_acc, 3),
            "Unknown Accuracy (%)": round(100.0 * mft_unk_acc, 3),
            "Macro F1 (%)": round(100.0 * mft_macro_f1, 3),
            "Weighted F1 (%)": round(100.0 * mft_weighted_f1, 3),
        },
        {
            "System": "First-Order HMM + Viterbi",
            "Overall Accuracy (%)": round(100.0 * overall_acc, 3),
            "Known Accuracy (%)": round(100.0 * known_acc, 3),
            "Unknown Accuracy (%)": round(100.0 * unk_acc, 3),
            "Macro F1 (%)": round(100.0 * macro_f1, 3),
            "Weighted F1 (%)": round(100.0 * weighted_f1, 3),
        },
    ]
    with open(outputs_dir / "baseline_comparison.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(baseline_rows[0].keys()))
        writer.writeheader()
        writer.writerows(baseline_rows)

    eval_summary = {
        "test_sentences": len(test_sents),
        "test_tokens": total_tokens,
        "known_tokens": known_total,
        "unknown_tokens": unk_total,
        "unknown_rate_pct": round(100.0 * unk_total / total_tokens, 3),
        "hmm": {
            "overall_accuracy": round(100.0 * overall_acc, 3),
            "known_accuracy": round(100.0 * known_acc, 3),
            "unknown_accuracy": round(100.0 * unk_acc, 3),
            "macro_f1": round(100.0 * macro_f1, 3),
            "weighted_f1": round(100.0 * weighted_f1, 3),
        },
        "mft_baseline": {
            "default_unk_tag": mft_default,
            "overall_accuracy": round(100.0 * mft_acc, 3),
            "known_accuracy": round(100.0 * mft_known_acc, 3),
            "unknown_accuracy": round(100.0 * mft_unk_acc, 3),
            "macro_f1": round(100.0 * mft_macro_f1, 3),
            "weighted_f1": round(100.0 * mft_weighted_f1, 3),
        },
        "top5_confusions": top5_confusions,
    }
    with open(outputs_dir / "wic_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(eval_summary, ensure_ascii=False, indent=2))
    return eval_summary


if __name__ == "__main__":
    run_evaluation()
