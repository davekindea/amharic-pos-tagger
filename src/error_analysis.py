"""Task 7: Systematic error analysis across WIC test set and GPAC manual evaluation sample."""

from __future__ import annotations

import collections
import json
from pathlib import Path

from src.preprocess import load_sentence_jsonl


def run_error_analysis(
    processed_dir: str | Path = "data/processed",
    outputs_dir: str | Path = "outputs",
) -> dict:
    processed_dir = Path(processed_dir)
    outputs_dir = Path(outputs_dir)

    train_sents = load_sentence_jsonl(processed_dir / "wic_train.jsonl")
    word_tag_dist: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    tag_freq: collections.Counter[str] = collections.Counter()
    for words, tags in train_sents:
        for w, t in zip(words, tags):
            word_tag_dist[w][t] += 1
            tag_freq[t] += 1

    with open(outputs_dir / "wic_test_predictions.jsonl", "r", encoding="utf-8") as f:
        wic_preds = [json.loads(line) for line in f if line.strip()]

    with open(outputs_dir / "gpac_manual_eval_results.json", "r", encoding="utf-8") as f:
        gpac_eval = json.load(f)["sentences"]

    categories: dict[str, list[dict]] = {
        "1_ambiguous_known_words": [],
        "2_unknown_morphological_words": [],
        "3_domain_shift_gpac": [],
        "4_rare_tags": [],
        "5_first_order_context_limit": [],
        "6_tokenisation_preprocessing_effects": [],
    }

    rare_tags = {t for t, c in tag_freq.items() if c < 300}

    # Scan WIC test predictions
    for rec in wic_preds:
        words = rec["words"]
        gold = rec["gold_tags"]
        pred = rec["pred_tags"]
        unks = rec["is_unk"]
        sent_str = " ".join(words)

        for i, (w, g, p, u) in enumerate(zip(words, gold, pred, unks)):
            if g == p:
                continue
            prev_info = f"{words[i-1]}/{gold[i-1]}->{pred[i-1]}" if i > 0 else "<BOS>"
            next_info = f"{words[i+1]}/{gold[i+1]}" if i + 1 < len(words) else "<EOS>"
            entry = {
                "source": "WIC_test",
                "sentence_id": rec["sentence_id"],
                "word": w,
                "position": i,
                "gold": g,
                "pred": p,
                "is_unk": u,
                "prev": prev_info,
                "next": next_info,
                "train_tag_counts": dict(word_tag_dist[w].most_common(4)) if w in word_tag_dist else {},
                "sentence": sent_str,
            }
            if not u and len(word_tag_dist[w]) >= 2 and len(categories["1_ambiguous_known_words"]) < 8:
                categories["1_ambiguous_known_words"].append(entry)
            if u and len(categories["2_unknown_morphological_words"]) < 8:
                categories["2_unknown_morphological_words"].append(entry)
            if g in rare_tags and len(categories["4_rare_tags"]) < 8:
                categories["4_rare_tags"].append(entry)
            # First-order context limit: known or unknown word whose gold tag is VREL/VP/AUX/CONJ
            # dependent on multi-word clause or punctuation/verb distance
            if (
                not u
                and i >= 2
                and gold[i - 1] == pred[i - 1]
                and g in {"VREL", "VP", "NP", "N", "V"}
                and len(categories["5_first_order_context_limit"]) < 8
            ):
                categories["5_first_order_context_limit"].append(entry)
            # Tokenisation / multi-word WIC quirk
            if (" " in w or any(ch in w for ch in ["/", "-", '"', "።", "፣"])) and len(
                categories["6_tokenisation_preprocessing_effects"]
            ) < 8:
                categories["6_tokenisation_preprocessing_effects"].append(entry)

    # Scan GPAC manual evaluation errors (Domain shift & OOV & punctuation)
    for rec in gpac_eval:
        words = rec["words"]
        gold = rec["gold_tags"]
        pred = rec["pred_tags"]
        unks = rec["is_unk"]
        sent_str = " ".join(words)
        for i, (w, g, p, u) in enumerate(zip(words, gold, pred, unks)):
            if g == p:
                continue
            entry = {
                "source": f"GPAC_{rec['domain_slice']}",
                "eval_id": rec["eval_id"],
                "word": w,
                "position": i,
                "gold": g,
                "pred": p,
                "is_unk": u,
                "sentence": sent_str,
            }
            if len(categories["3_domain_shift_gpac"]) < 12:
                categories["3_domain_shift_gpac"].append(entry)
            if w in {"?", "(", ")", "፡", "፡፡"} and len(categories["6_tokenisation_preprocessing_effects"]) < 12:
                categories["6_tokenisation_preprocessing_effects"].append(entry)

    with open(outputs_dir / "error_analysis_examples.json", "w", encoding="utf-8") as f:
        json.dump(categories, f, ensure_ascii=False, indent=2)

    print("Error analysis summary counts:")
    for k, v in categories.items():
        print(f"  {k}: {len(v)} examples collected")
    return categories


if __name__ == "__main__":
    run_error_analysis()
