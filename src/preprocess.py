"""Task 1: WIC corpus preprocessing, tokenisation, and article-level splitting."""

from __future__ import annotations

import collections
import csv
import gzip
import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


RANDOM_SEED = 42
SENTENCE_END_CHARS = {"።"}
TRAILING_AMH_PUNC = ("።", "፣", "፤")

# Punctuation characters separated as standalone tokens during raw-text tokenisation
# (matching WIC conventions: hyphens inside compounds like ጸረ-ሰላም and slashes inside
# dates/abbreviations like ፍ/ቤት, 26/1993, and decimal dots like 6.8 are preserved).
SPLIT_PUNCT_PATTERN = re.compile(
    r"([።፣፤፡፥፦፧፨!?,\;()\[\]{}\"«»“”‘’])"
)
TRAILING_DOT_COLON_PATTERN = re.compile(r"(?<!\d)([.:])(?=\s|$)")


def tokenize_text(text: str) -> list[str]:
    """Tokenise raw Amharic text using the same rules adopted for WIC in Task 1.

    Separates Ethiopic and standard punctuation marks into standalone tokens while
    preserving internal hyphens (compound words), internal slashes (abbreviations
    and dates such as ፍ/ቤት, 26/1993), and decimal points in numbers (e.g., 6.8).
    """
    text = text.strip()
    if not text:
        return []
    spaced = SPLIT_PUNCT_PATTERN.sub(r" \1 ", text)
    spaced = TRAILING_DOT_COLON_PATTERN.sub(r" \1", spaced)
    return [tok for tok in spaced.split() if tok]


@dataclass
class SentenceRecord:
    sentence_id: int
    doc_id: str
    is_title: bool
    words: list[str]
    tags: list[str]


@dataclass
class PreprocessingStats:
    raw_total_lines: int = 0
    markup_doc: int = 0
    markup_title_open: int = 0
    markup_title_close: int = 0
    markup_dateline: int = 0
    raw_token_lines: int = 0
    fixed_missing_tag_arat_neteb: int = 0
    dropped_non_token_two_col: int = 0
    dropped_empty_tokens: int = 0
    dropped_unsegmented_punc_sentences: int = 0
    dropped_corrupted_punc_merged: int = 0
    fixed_mistagged_arat_neteb: int = 0
    split_trailing_punc_tokens: int = 0
    multiword_tokens_kept: int = 0
    unicode_homophone_merges: int = 0
    total_sentences: int = 0
    total_tokens: int = 0
    decisions: list[dict[str, str | int]] = field(default_factory=list)

    def build_decisions_log(self) -> list[dict[str, str | int]]:
        self.decisions = [
            {
                "Rule": "Structural markup skipped (<doc>, <title>, </title>, <dateline>)",
                "Action": "Used <doc> and <title>/</title> for boundaries; skipped markup lines",
                "Count": (
                    self.markup_doc
                    + self.markup_title_open
                    + self.markup_title_close
                    + self.markup_dateline
                ),
            },
            {
                "Rule": "Missing POS tag on '።\\t::' (2-column line)",
                "Action": "Fixed by assigning POS tag PUNC",
                "Count": self.fixed_missing_tag_arat_neteb,
            },
            {
                "Rule": "Stray numeric article-footer 2-column lines (e.g. '1\\t1', '75\\t75')",
                "Action": "Dropped (non-token HTML/page artifacts with no POS tag)",
                "Count": self.dropped_non_token_two_col,
            },
            {
                "Rule": "Empty word token lines ('\\tPUNC\\t', '\\tV\\t', '\\tVN\\t')",
                "Action": "Dropped",
                "Count": self.dropped_empty_tokens,
            },
            {
                "Rule": "Unsegmented full-sentence lines mistagged as single PUNC",
                "Action": "Dropped (lack word-level gold POS tags)",
                "Count": self.dropped_unsegmented_punc_sentences,
            },
            {
                "Rule": "Corrupted PUNC lines merging Ethiopic text and punctuation",
                "Action": "Replaced trailing '።' with ('።', 'PUNC') where sentence-final; dropped corrupted prefix/token",
                "Count": self.dropped_corrupted_punc_merged,
            },
            {
                "Rule": "Sentence-ending '።' mistagged as V, CONJ, or NUMC",
                "Action": "Fixed POS tag to PUNC",
                "Count": self.fixed_mistagged_arat_neteb,
            },
            {
                "Rule": "Trailing Amharic punctuation (።, ፣, ፤) glued to non-PUNC token",
                "Action": "Split into (word, original_tag) + (punct, PUNC)",
                "Count": self.split_trailing_punc_tokens,
            },
            {
                "Rule": "WIC multi-word expression tokens (internal space, e.g. 'ኪሎ ሜትር\\tN')",
                "Action": "Kept intact to preserve original word-tag alignment",
                "Count": self.multiword_tokens_kept,
            },
            {
                "Rule": "Punctuation tokens (PUNC)",
                "Action": "Kept all PUNC tokens as boundary and syntactic cues",
                "Count": 0,  # updated after parsing
            },
            {
                "Rule": "Amharic Unicode homophone normalisation",
                "Action": "None applied (preserved exact WIC surface orthography)",
                "Count": self.unicode_homophone_merges,
            },
        ]
        return self.decisions


def _has_ethiopic_letter(text: str) -> bool:
    """Return True if text contains Ethiopic syllabic letters (excluding Ethiopic punctuation/numerals)."""
    return any(
        ("\u1200" <= ch <= "\u135a")
        or ("\u1380" <= ch <= "\u139f")
        or ("\u2d80" <= ch <= "\u2ddf")
        or ("\uab00" <= ch <= "\uab2f")
        for ch in text
    )


def parse_wic_corpus(
    wic_gz_path: str | Path,
) -> tuple[list[tuple[str, list[SentenceRecord]]], PreprocessingStats]:
    """Parse raw wic.vert.gz into ordered articles -> sentences of (word, tag) pairs."""
    stats = PreprocessingStats()
    articles: list[tuple[str, list[SentenceRecord]]] = []

    current_doc_id: str | None = None
    current_doc_sents: list[SentenceRecord] = []
    cur_words: list[str] = []
    cur_tags: list[str] = []
    in_title = False
    global_sent_id = 0

    def flush_sentence(is_title_sent: bool) -> None:
        nonlocal cur_words, cur_tags, global_sent_id
        if cur_words:
            assert current_doc_id is not None
            global_sent_id += 1
            current_doc_sents.append(
                SentenceRecord(
                    sentence_id=global_sent_id,
                    doc_id=current_doc_id,
                    is_title=is_title_sent,
                    words=cur_words,
                    tags=cur_tags,
                )
            )
            cur_words = []
            cur_tags = []

    def flush_doc() -> None:
        nonlocal current_doc_id, current_doc_sents
        flush_sentence(in_title)
        if current_doc_id is not None and current_doc_sents:
            articles.append((current_doc_id, current_doc_sents))
        current_doc_sents = []

    with gzip.open(wic_gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            stats.raw_total_lines += 1
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue

            if line.startswith("<doc "):
                flush_doc()
                m = re.search(r'id="([^"]+)"', line)
                current_doc_id = m.group(1) if m else f"doc_{len(articles)+1}"
                stats.markup_doc += 1
                in_title = False
                continue
            if line == "<title>":
                flush_sentence(False)
                in_title = True
                stats.markup_title_open += 1
                continue
            if line == "</title>":
                flush_sentence(True)
                in_title = False
                stats.markup_title_close += 1
                continue
            if line.startswith("<dateline"):
                stats.markup_dateline += 1
                continue

            stats.raw_token_lines += 1
            parts = line.split("\t")

            # Handle malformed 2-column lines
            if len(parts) != 3:
                if len(parts) == 2 and parts[0].strip() == "።":
                    stats.fixed_missing_tag_arat_neteb += 1
                    cur_words.append("።")
                    cur_tags.append("PUNC")
                    flush_sentence(in_title)
                else:
                    stats.dropped_non_token_two_col += 1
                continue

            word, tag, translit = parts
            word = word.strip()
            tag = tag.strip()

            # Drop empty word or tag tokens
            if not word or not tag:
                stats.dropped_empty_tokens += 1
                continue

            # Handle corrupted PUNC tokens that actually contain full sentences or Ethiopic words
            if tag == "PUNC":
                if len(word.split()) >= 4 and word.endswith("።"):
                    stats.dropped_unsegmented_punc_sentences += 1
                    continue
                if _has_ethiopic_letter(word):
                    stats.dropped_corrupted_punc_merged += 1
                    if word.endswith("።"):
                        cur_words.append("።")
                        cur_tags.append("PUNC")
                        flush_sentence(in_title)
                    continue

            # Fix mistagged standalone '።'
            if word == "።" and tag != "PUNC":
                tag = "PUNC"
                stats.fixed_mistagged_arat_neteb += 1

            # Split glued trailing Amharic punctuation on non-PUNC tokens
            if tag != "PUNC" and len(word) > 1 and word[-1] in TRAILING_AMH_PUNC:
                punc_char = word[-1]
                base_word = word[:-1].strip()
                stats.split_trailing_punc_tokens += 1
                if base_word:
                    if " " in base_word:
                        stats.multiword_tokens_kept += 1
                    cur_words.append(base_word)
                    cur_tags.append(tag)
                cur_words.append(punc_char)
                cur_tags.append("PUNC")
                if punc_char in SENTENCE_END_CHARS:
                    flush_sentence(in_title)
                continue

            if " " in word:
                stats.multiword_tokens_kept += 1

            cur_words.append(word)
            cur_tags.append(tag)

            if word in SENTENCE_END_CHARS and tag == "PUNC":
                flush_sentence(in_title)

    flush_doc()

    all_sents = [s for _, sents in articles for s in sents]
    stats.total_sentences = len(all_sents)
    stats.total_tokens = sum(len(s.words) for s in all_sents)
    punc_count = sum(1 for s in all_sents for t in s.tags if t == "PUNC")
    stats.build_decisions_log()
    for d in stats.decisions:
        if d["Rule"] == "Punctuation tokens (PUNC)":
            d["Count"] = punc_count
    return articles, stats


def split_articles(
    articles: list[tuple[str, list[SentenceRecord]]],
    seed: int = RANDOM_SEED,
) -> dict[str, list[tuple[str, list[SentenceRecord]]]]:
    """Split WIC articles 80/10/10 into train, validation, and test subsets."""
    shuffled = list(articles)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = round(0.80 * n)
    n_val = round(0.10 * n)
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def write_sentence_tsv(
    sentences: Iterable[SentenceRecord],
    out_path: str | Path,
) -> None:
    """Write sentence-level corpus in TSV format: Sentence ID, Word, POS tag."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["Sentence ID", "Word", "POS tag"])
        for local_sid, sent in enumerate(sentences, start=1):
            for w, t in zip(sent.words, sent.tags):
                writer.writerow([local_sid, w, t])


def write_sentence_jsonl(
    sentences: Iterable[SentenceRecord],
    out_path: str | Path,
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for local_sid, sent in enumerate(sentences, start=1):
            rec = {
                "sentence_id": local_sid,
                "global_sentence_id": sent.sentence_id,
                "doc_id": sent.doc_id,
                "is_title": sent.is_title,
                "words": sent.words,
                "tags": sent.tags,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_sentence_jsonl(path: str | Path) -> list[tuple[list[str], list[str]]]:
    """Load sentence-level (words, tags) pairs from processed JSONL."""
    data: list[tuple[list[str], list[str]]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            data.append((rec["words"], rec["tags"]))
    return data


def compute_subset_metrics(
    name: str, subset_articles: list[tuple[str, list[SentenceRecord]]]
) -> dict[str, int | float | str]:
    sents = [s for _, doc_sents in subset_articles for s in doc_sents]
    words = [w for s in sents for w in s.words]
    tags = [t for s in sents for t in s.tags]
    return {
        "Subset": name,
        "Articles": len(subset_articles),
        "Sentences": len(sents),
        "Tokens": len(words),
        "Word Types": len(set(words)),
        "POS Tags": len(set(tags)),
        "Mean Sent Length": round(len(words) / len(sents), 2) if sents else 0.0,
    }


def run_preprocessing(
    wic_gz_path: str | Path = "data/raw/wic.vert.gz",
    processed_dir: str | Path = "data/processed",
    outputs_dir: str | Path = "outputs",
    seed: int = RANDOM_SEED,
) -> dict:
    """Execute full Task 1 preprocessing and save all deliverables."""
    processed_dir = Path(processed_dir)
    outputs_dir = Path(outputs_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    articles, stats = parse_wic_corpus(wic_gz_path)
    splits = split_articles(articles, seed=seed)

    all_sents = [s for _, doc_sents in articles for s in doc_sents]
    write_sentence_tsv(all_sents, processed_dir / "wic_all.tsv")
    write_sentence_jsonl(all_sents, processed_dir / "wic_all.jsonl")

    summary_rows = []
    for split_name in ("train", "val", "test"):
        sub_arts = splits[split_name]
        sub_sents = [s for _, doc_sents in sub_arts for s in doc_sents]
        write_sentence_tsv(sub_sents, processed_dir / f"wic_{split_name}.tsv")
        write_sentence_jsonl(sub_sents, processed_dir / f"wic_{split_name}.jsonl")
        summary_rows.append(compute_subset_metrics(split_name.capitalize(), sub_arts))

    summary_rows.append(compute_subset_metrics("Overall", articles))

    # Write subset summary CSV
    with open(outputs_dir / "subset_summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Tag inventory (overall and train)
    overall_tag_counts = collections.Counter(t for s in all_sents for t in s.tags)
    train_sents = [s for _, doc_sents in splits["train"] for s in doc_sents]
    train_tag_counts = collections.Counter(t for s in train_sents for t in s.tags)
    total_overall_tokens = sum(overall_tag_counts.values())
    total_train_tokens = sum(train_tag_counts.values())

    tag_rows = []
    for tag, cnt in overall_tag_counts.most_common():
        tr_cnt = train_tag_counts.get(tag, 0)
        tag_rows.append(
            {
                "Tag": tag,
                "Overall Count": cnt,
                "Overall Share (%)": round(100.0 * cnt / total_overall_tokens, 3),
                "Train Count": tr_cnt,
                "Train Share (%)": round(100.0 * tr_cnt / total_train_tokens, 3),
            }
        )
    with open(outputs_dir / "tag_inventory.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tag_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tag_rows)

    # Decisions CSV
    with open(
        outputs_dir / "preprocessing_decisions.csv", "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["Rule", "Action", "Count"])
        writer.writeheader()
        writer.writerows(stats.decisions)

    summary_json = {
        "random_seed": seed,
        "raw_total_lines": stats.raw_total_lines,
        "raw_token_lines": stats.raw_token_lines,
        "total_articles": len(articles),
        "total_sentences": stats.total_sentences,
        "total_tokens": stats.total_tokens,
        "distinct_tags": len(overall_tag_counts),
        "subsets": summary_rows,
        "decisions": stats.decisions,
    }
    with open(outputs_dir / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    return summary_json


if __name__ == "__main__":
    res = run_preprocessing()
    print(json.dumps(res, ensure_ascii=False, indent=2))
