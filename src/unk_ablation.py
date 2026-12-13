"""Validation ablation study for unknown-word (<UNK>) classes and homophone folding."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.hmm import estimate_hmm, evaluate_model_on_sentences
from src.preprocess import load_sentence_jsonl
from src.unk_classes import UnkMapper


def run_unk_ablation(
    processed_dir: str | Path = "data/processed",
    outputs_dir: str | Path = "outputs",
    alpha: float = 0.01,
    k: int = 1,
) -> list[dict]:
    processed_dir = Path(processed_dir)
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    train_sents = load_sentence_jsonl(processed_dir / "wic_train.jsonl")
    val_sents = load_sentence_jsonl(processed_dir / "wic_val.jsonl")
    train_words = [w for words, _ in train_sents for w in words]

    configs = [
        ("1. Baseline (<UNK> only)", dict(use_punc_num_latin=False, use_prefixes=False, use_suffixes=False, use_homophone_folding=False)),
        ("2. + Punct / Num / Latin", dict(use_punc_num_latin=True, use_prefixes=False, use_suffixes=False, use_homophone_folding=False)),
        ("3. + Suffixes (top 60)", dict(use_punc_num_latin=True, use_prefixes=False, use_suffixes=True, use_homophone_folding=False)),
        ("4. + Prefixes (top 120)", dict(use_punc_num_latin=True, use_prefixes=True, use_suffixes=True, use_homophone_folding=False)),
        ("5. + Homophone folding (full)", dict(use_punc_num_latin=True, use_prefixes=True, use_suffixes=True, use_homophone_folding=True)),
    ]

    rows: list[dict] = []
    for name, kwargs in configs:
        mapper = UnkMapper.fit(train_words, **kwargs)
        model = estimate_hmm(train_sents, alpha=alpha, unk_threshold_k=k, unk_mapper=mapper)
        metrics = evaluate_model_on_sentences(model, val_sents)
        row = {
            "Configuration": name,
            "Val Accuracy (%)": round(100.0 * metrics["accuracy"], 3),
            "Val Known Acc (%)": round(100.0 * metrics["known_accuracy"], 3),
            "Val UNK Acc (%)": round(100.0 * metrics["unk_accuracy"], 3),
            "Val Macro F1 (%)": round(100.0 * metrics["macro_f1"], 3),
        }
        rows.append(row)
        print(f"{name:32s} | Val Acc={row['Val Accuracy (%)']:.3f}% | UNK={row['Val UNK Acc (%)']:.3f}% | Macro F1={row['Val Macro F1 (%)']:.3f}%")

    with open(outputs_dir / "unk_ablation.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(outputs_dir / "unk_ablation.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    return rows


if __name__ == "__main__":
    run_unk_ablation()
