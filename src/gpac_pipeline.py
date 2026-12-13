"""Task 6: Apply the trained HMM + Viterbi tagger to the unannotated GPAC corpus."""

from __future__ import annotations

import collections
import csv
import json
import os
import re
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from src.hmm import HMMModel
from src.preprocess import tokenize_text
from src.viterbi import viterbi_decode


OFFSETS = [
    ("blog_sports", 0.0),
    ("business_economy", 0.2),
    ("modern_news", 0.4),
    ("religious_narrative", 0.6),
    ("general_prose", 0.8),
]


def _ethiopic_char_ratio(text: str) -> float:
    non_space = [c for c in text if not c.isspace()]
    if not non_space:
        return 0.0
    eth = sum(1 for c in non_space if "\u1200" <= c <= "\u137f")
    return eth / len(non_space)


def extract_gpac_sentences(
    gpac_path: str | Path = "data/raw/GPAC.txt",
    per_offset: int = 120,
    min_tokens: int = 6,
    max_tokens: int = 45,
) -> list[dict]:
    """Deterministically extract stratified Amharic sentences across 5 offsets of GPAC.txt."""
    gpac_path = Path(gpac_path)
    file_size = os.path.getsize(gpac_path)
    extracted: list[dict] = []
    seen_texts: set[str] = set()

    with open(gpac_path, "rb") as f:
        for domain_label, frac in OFFSETS:
            pos = int(file_size * frac)
            f.seek(pos)
            # Read 350 KB UTF-8 window at each offset
            raw_bytes = f.read(350_000)
            chunk = raw_bytes.decode("utf-8", errors="ignore")
            # Drop first partial fragment if seeking mid-stream
            if frac > 0.0:
                first_end = chunk.find("፡፡")
                if first_end == -1:
                    first_end = chunk.find("።")
                if first_end != -1:
                    chunk = chunk[first_end + 2 :]

            # Normalise GPAC sentence terminators (፡፡ and :: -> ።) and collapse whitespace
            chunk = chunk.replace("፡፡", "።").replace("::", "።")
            chunk = re.sub(r"\s+", " ", chunk)

            # Split into candidate sentences keeping terminator
            parts = re.split(r"(?<=[።?!])\s*", chunk)
            count_here = 0
            for cand in parts:
                cand = cand.strip()
                if not cand or not cand.endswith(("።", "?", "!")):
                    continue
                if _ethiopic_char_ratio(cand) < 0.70:
                    continue
                # Must start with an Ethiopic letter (skip leading fragments/parentheticals)
                if not ("\u1200" <= cand[0] <= "\u135a"):
                    continue
                tokens = tokenize_text(cand)
                if not (min_tokens <= len(tokens) <= max_tokens):
                    continue
                if cand in seen_texts:
                    continue
                seen_texts.add(cand)
                extracted.append(
                    {
                        "sentence_id": len(extracted) + 1,
                        "domain_slice": domain_label,
                        "text": cand,
                        "tokens": tokens,
                    }
                )
                count_here += 1
                if count_here >= per_offset:
                    break

    return extracted


def run_gpac_application(
    gpac_path: str | Path = "data/raw/GPAC.txt",
    model_dir: str | Path = "models",
    outputs_dir: str | Path = "outputs",
) -> dict:
    """Extract >=500 GPAC sentences, tag automatically, and save separate application outputs."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    model = HMMModel.load(model_dir)

    sentences = extract_gpac_sentences(gpac_path, per_offset=120)
    total_tokens = 0
    unk_tokens = 0
    unk_counter: collections.Counter[str] = collections.Counter()
    tag_counter: collections.Counter[str] = collections.Counter()
    domain_unk: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])

    # Save CSV and TSV with exact requested columns: Sentence ID, Word, Predicted tag
    tsv_path = outputs_dir / "gpac_auto_tagged.tsv"
    csv_path = outputs_dir / "gpac_auto_tagged.csv"
    eval_candidates: list[dict] = []

    with (
        open(tsv_path, "w", encoding="utf-8", newline="") as ft,
        open(csv_path, "w", encoding="utf-8", newline="") as fc,
    ):
        wt = csv.writer(ft, delimiter="\t", lineterminator="\n")
        wc = csv.writer(fc, lineterminator="\n")
        wt.writerow(["Sentence ID", "Word", "Predicted tag"])
        wc.writerow(["Sentence ID", "Word", "Predicted tag"])

        domain_taken: collections.Counter[str] = collections.Counter()
        for rec in sentences:
            sid = rec["sentence_id"]
            tokens = rec["tokens"]
            dom = rec["domain_slice"]
            mapped_tokens, is_unk = model.encode_words(tokens)
            preds, log_prob, _ = viterbi_decode(
                mapped_tokens,
                model.tags,
                model.word_to_idx,
                model.unk_idx,
                model.log_pi,
                model.log_A,
                model.log_B,
            )
            for w, p, u in zip(tokens, preds, is_unk):
                wt.writerow([sid, w, p])
                wc.writerow([sid, w, p])
                total_tokens += 1
                domain_unk[dom][1] += 1
                tag_counter[p] += 1
                if u:
                    unk_tokens += 1
                    domain_unk[dom][0] += 1
                    unk_counter[w] += 1

            # Pick 5 clean medium-length sentences per domain slice (25 total) for manual eval
            if domain_taken[dom] < 5 and 8 <= len(tokens) <= 18:
                eval_candidates.append(
                    {
                        "eval_id": len(eval_candidates) + 1,
                        "source_gpac_sentence_id": sid,
                        "domain_slice": dom,
                        "text": rec["text"],
                        "tokens": tokens,
                        "model_pred_tags": preds,
                        "is_unk": is_unk,
                    }
                )
                domain_taken[dom] += 1

    with open(outputs_dir / "gpac_eval_candidates_25.json", "w", encoding="utf-8") as f:
        json.dump(eval_candidates, f, ensure_ascii=False, indent=2)

    oov_rate = 100.0 * unk_tokens / total_tokens if total_tokens else 0.0
    summary = {
        "sentences_extracted": len(sentences),
        "total_tokens": total_tokens,
        "unknown_tokens": unk_tokens,
        "unknown_rate_pct": round(oov_rate, 3),
        "top_unknown_words": unk_counter.most_common(25),
        "domain_oov_breakdown": {
            d: {
                "tokens": tot,
                "unknown": unk,
                "unknown_rate_pct": round(100.0 * unk / tot, 3) if tot else 0.0,
            }
            for d, (unk, tot) in domain_unk.items()
        },
        "predicted_tag_distribution": tag_counter.most_common(),
    }
    with open(outputs_dir / "gpac_application_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"GPAC application: {len(sentences)} sentences, {total_tokens} tokens, "
        f"{unk_tokens} unknown ({oov_rate:.2f}%)"
    )
    return summary


def evaluate_manual_gpac(
    manual_eval_path: str | Path = "data/processed/gpac_manual_eval_25.jsonl",
    model_dir: str | Path = "models",
    outputs_dir: str | Path = "outputs",
) -> dict:
    """Evaluate the trained HMM tagger against the manually annotated GPAC sample."""
    manual_eval_path = Path(manual_eval_path)
    outputs_dir = Path(outputs_dir)
    if not manual_eval_path.exists():
        raise FileNotFoundError(f"Manual GPAC evaluation file not found: {manual_eval_path}")

    model = HMMModel.load(model_dir)
    gold_all: list[str] = []
    pred_all: list[str] = []
    known_c = known_t = unk_c = unk_t = 0
    rows_out = []

    with open(manual_eval_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    for rec in records:
        words = rec["words"]
        gold = rec["gold_tags"]
        mapped_words, is_unk = model.encode_words(words)
        preds, _, _ = viterbi_decode(
            mapped_words,
            model.tags,
            model.word_to_idx,
            model.unk_idx,
            model.log_pi,
            model.log_A,
            model.log_B,
        )
        rows_out.append(
            {
                "eval_id": rec["eval_id"],
                "domain_slice": rec["domain_slice"],
                "words": words,
                "gold_tags": gold,
                "pred_tags": preds,
                "is_unk": is_unk,
            }
        )
        for g, p, u in zip(gold, preds, is_unk):
            gold_all.append(g)
            pred_all.append(p)
            if u:
                unk_t += 1
                if g == p:
                    unk_c += 1
            else:
                known_t += 1
                if g == p:
                    known_c += 1

    observed_labels = sorted(set(gold_all) | set(pred_all))
    acc = float(accuracy_score(gold_all, pred_all))
    macro_f1 = float(f1_score(gold_all, pred_all, labels=sorted(set(gold_all)), average="macro", zero_division=0))
    macro_f1_all31 = float(f1_score(gold_all, pred_all, labels=model.tags, average="macro", zero_division=0))

    summary = {
        "manual_sentences": len(records),
        "manual_tokens": len(gold_all),
        "known_tokens": known_t,
        "unknown_tokens": unk_t,
        "unknown_rate_pct": round(100.0 * unk_t / len(gold_all), 3),
        "accuracy_pct": round(100.0 * acc, 3),
        "known_accuracy_pct": round(100.0 * known_c / known_t, 3) if known_t else 0.0,
        "unknown_accuracy_pct": round(100.0 * unk_c / unk_t, 3) if unk_t else 0.0,
        "macro_f1_observed_tags_pct": round(100.0 * macro_f1, 3),
        "macro_f1_all_31_tags_pct": round(100.0 * macro_f1_all31, 3),
        "observed_tags_count": len(observed_labels),
    }

    with open(outputs_dir / "gpac_manual_eval_results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "sentences": rows_out}, f, ensure_ascii=False, indent=2)

    print("GPAC manual evaluation:", json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    run_gpac_application()
    if Path("data/processed/gpac_manual_eval_25.jsonl").exists():
        evaluate_manual_gpac()
