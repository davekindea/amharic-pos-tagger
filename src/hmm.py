"""Task 2: Supervised first-order HMM parameter estimation, add-alpha smoothing, and validation tuning."""

from __future__ import annotations

import collections
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import f1_score

from src.preprocess import load_sentence_jsonl
from src.unk_classes import UnkMapper
from src.viterbi import viterbi_decode


UNK_TOKEN = "<UNK>"


@dataclass
class HMMModel:
    tags: list[str]
    tag_to_idx: dict[str, int]
    vocab: list[str]            # Emission symbols: known words [0..unk_idx-1] + <UNK> classes [unk_idx..]
    word_to_idx: dict[str, int] # Emission symbol -> column index in B
    unk_idx: int                # Index |V| (start of <UNK> columns) in emission matrix B
    alpha: float
    unk_threshold_k: int
    pi: np.ndarray              # shape (|T|,)
    A: np.ndarray               # shape (|T|, |T|)
    B: np.ndarray               # shape (|T|, |V|+1)
    log_pi: np.ndarray
    log_A: np.ndarray
    log_B: np.ndarray
    unk_mapper: UnkMapper | None = None

    def encode_words(self, words: list[str]) -> tuple[list[str], list[bool]]:
        """Map raw words to known vocabulary (with homophone folding) or <UNK> class tokens."""
        mapped: list[str] = []
        is_unk: list[bool] = []
        for w in words:
            norm_w = self.unk_mapper.normalize(w) if self.unk_mapper else w
            if norm_w in self.word_to_idx and self.word_to_idx[norm_w] < self.unk_idx:
                mapped.append(norm_w)
                is_unk.append(False)
            else:
                unk_tok = self.unk_mapper.map_unk(w) if self.unk_mapper else UNK_TOKEN
                mapped.append(unk_tok if unk_tok in self.word_to_idx else UNK_TOKEN)
                is_unk.append(True)
        return mapped, is_unk

    def save(self, model_dir: str | Path = "models") -> None:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            model_dir / "hmm_params.npz",
            pi=self.pi,
            A=self.A,
            B=self.B,
            log_pi=self.log_pi,
            log_A=self.log_A,
            log_B=self.log_B,
        )
        meta = {
            "tags": self.tags,
            "vocab": self.vocab,
            "unk_token": UNK_TOKEN,
            "unk_idx": self.unk_idx,
            "alpha": self.alpha,
            "unk_threshold_k": self.unk_threshold_k,
            "unk_mapper": {
                "prefixes": self.unk_mapper.prefixes,
                "suffixes": self.unk_mapper.suffixes,
                "use_punc_num_latin": self.unk_mapper.use_punc_num_latin,
                "use_prefixes": self.unk_mapper.use_prefixes,
                "use_suffixes": self.unk_mapper.use_suffixes,
                "use_homophone_folding": self.unk_mapper.use_homophone_folding,
            } if self.unk_mapper else None,
        }
        with open(model_dir / "hmm_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, model_dir: str | Path = "models") -> "HMMModel":
        model_dir = Path(model_dir)
        with open(model_dir / "hmm_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        arrays = np.load(model_dir / "hmm_params.npz")
        tags = meta["tags"]
        vocab = meta["vocab"]
        um_meta = meta.get("unk_mapper")
        unk_mapper = UnkMapper(**um_meta) if um_meta else None
        return cls(
            tags=tags,
            tag_to_idx={t: i for i, t in enumerate(tags)},
            vocab=vocab,
            word_to_idx={w: i for i, w in enumerate(vocab)},
            unk_idx=int(meta["unk_idx"]),
            alpha=float(meta["alpha"]),
            unk_threshold_k=int(meta["unk_threshold_k"]),
            pi=arrays["pi"],
            A=arrays["A"],
            B=arrays["B"],
            log_pi=arrays["log_pi"],
            log_A=arrays["log_A"],
            log_B=arrays["log_B"],
            unk_mapper=unk_mapper,
        )


def estimate_hmm(
    train_sentences: list[tuple[list[str], list[str]]],
    alpha: float,
    unk_threshold_k: int,
    unk_mapper: UnkMapper | None = None,
) -> HMMModel:
    """Estimate smoothed pi, A, and B via MLE + add-alpha smoothing on training sentences."""
    if not train_sentences:
        raise ValueError("Training set is empty.")

    if unk_mapper is None:
        train_words = [w for words, _ in train_sentences for w in words]
        unk_mapper = UnkMapper.fit(train_words)

    # Raw word and tag counts over training set only (with homophone normalisation)
    raw_word_counts: collections.Counter[str] = collections.Counter()
    tag_set: set[str] = set()
    for words, tags in train_sentences:
        raw_word_counts.update(unk_mapper.normalize(w) for w in words)
        tag_set.update(tags)

    tags_list = sorted(tag_set)
    tag_to_idx = {t: i for i, t in enumerate(tags_list)}
    num_tags = len(tags_list)

    # Known vocabulary V: training words with frequency > k, plus <UNK> class tokens
    known_words = sorted(w for w, c in raw_word_counts.items() if c > unk_threshold_k)
    unk_class_tokens = unk_mapper.all_unk_tokens()
    vocab = known_words + [t for t in unk_class_tokens if t not in set(known_words)]
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    vocab_size = len(vocab)
    unk_idx = word_to_idx[UNK_TOKEN]

    # Raw count arrays
    init_counts = np.zeros(num_tags, dtype=np.float64)
    trans_counts = np.zeros((num_tags, num_tags), dtype=np.float64)
    emit_counts = np.zeros((num_tags, vocab_size), dtype=np.float64)

    known_set = set(known_words)
    for words, tags in train_sentences:
        t0_idx = tag_to_idx[tags[0]]
        init_counts[t0_idx] += 1.0

        for i, (w, t) in enumerate(zip(words, tags)):
            ti = tag_to_idx[t]
            nw = unk_mapper.normalize(w)
            mapped_w = nw if nw in known_set else unk_mapper.map_unk(w)
            wi = word_to_idx.get(mapped_w, unk_idx)
            emit_counts[ti, wi] += 1.0
            if i > 0:
                prev_ti = tag_to_idx[tags[i - 1]]
                trans_counts[prev_ti, ti] += 1.0

    # A. Initial probabilities with add-alpha smoothing
    total_sents = float(len(train_sentences))
    pi = (init_counts + alpha) / (total_sents + alpha * num_tags)

    # B. Transition probabilities with add-alpha smoothing
    # Row sum of trans_counts is C(t', .), counting only non-final occurrences
    trans_row_totals = trans_counts.sum(axis=1, keepdims=True)
    A = (trans_counts + alpha) / (trans_row_totals + alpha * num_tags)

    # C. Emission probabilities with add-alpha smoothing
    tag_totals = emit_counts.sum(axis=1, keepdims=True)
    B = (emit_counts + alpha) / (tag_totals + alpha * vocab_size)

    return HMMModel(
        tags=tags_list,
        tag_to_idx=tag_to_idx,
        vocab=vocab,
        word_to_idx=word_to_idx,
        unk_idx=unk_idx,
        alpha=alpha,
        unk_threshold_k=unk_threshold_k,
        pi=pi,
        A=A,
        B=B,
        log_pi=np.log(pi),
        log_A=np.log(A),
        log_B=np.log(B),
        unk_mapper=unk_mapper,
    )


def evaluate_model_on_sentences(
    model: HMMModel,
    sentences: list[tuple[list[str], list[str]]],
) -> dict[str, float | int]:
    """Decode a list of labelled sentences and return accuracy & macro F1 metrics."""
    gold_all: list[str] = []
    pred_all: list[str] = []
    known_correct = 0
    known_total = 0
    unk_correct = 0
    unk_total = 0

    for words, gold_tags in sentences:
        mapped_words, is_unk = model.encode_words(words)
        pred_tags, _, _ = viterbi_decode(
            mapped_words,
            model.tags,
            model.word_to_idx,
            model.unk_idx,
            model.log_pi,
            model.log_A,
            model.log_B,
        )
        for g, p, u in zip(gold_tags, pred_tags, is_unk):
            gold_all.append(g)
            pred_all.append(p)
            if u:
                unk_total += 1
                if g == p:
                    unk_correct += 1
            else:
                known_total += 1
                if g == p:
                    known_correct += 1

    total = len(gold_all)
    correct = known_correct + unk_correct
    macro_f1 = float(f1_score(gold_all, pred_all, labels=model.tags, average="macro", zero_division=0))
    return {
        "tokens": total,
        "accuracy": correct / total if total else 0.0,
        "known_accuracy": known_correct / known_total if known_total else 0.0,
        "unk_accuracy": unk_correct / unk_total if unk_total else 0.0,
        "known_tokens": known_total,
        "unk_tokens": unk_total,
        "macro_f1": macro_f1,
    }


def export_hmm_deliverables(
    model: HMMModel,
    train_sentences: list[tuple[list[str], list[str]]],
    outputs_dir: str | Path = "outputs",
) -> None:
    """Save pi table, A CSV + heatmap, top-words B table, and full B file."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Raw init counts for table transparency
    init_counts = collections.Counter(tags[0] for _, tags in train_sentences)
    total_sents = len(train_sentences)

    # 1. pi table
    with open(outputs_dir / "pi_table.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Tag", "Init Count", "MLE pi(t)", f"Smoothed pi(t) (alpha={model.alpha})"])
        for idx, tag in sorted(enumerate(model.tags), key=lambda x: -model.pi[x[0]]):
            cnt = init_counts.get(tag, 0)
            mle = cnt / total_sents
            writer.writerow([tag, cnt, f"{mle:.6f}", f"{model.pi[idx]:.6f}"])

    # 2. A |T| x |T| matrix CSV
    with open(outputs_dir / "transition_matrix.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["From \\ To"] + model.tags)
        for i, t_from in enumerate(model.tags):
            writer.writerow([t_from] + [f"{model.A[i, j]:.6f}" for j in range(len(model.tags))])

    # 3. A heatmap PNG
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(
        model.A,
        xticklabels=model.tags,
        yticklabels=model.tags,
        cmap="YlGnBu",
        ax=ax,
        cbar_kws={"label": "Transition Probability A(t' -> t)"},
    )
    ax.set_title(
        f"HMM Transition Probability Matrix A (alpha={model.alpha}, k={model.unk_threshold_k})",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("Next Tag (t)")
    ax.set_ylabel("Previous Tag (t')")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(outputs_dir / "transition_heatmap.png", dpi=200)
    plt.close(fig)

    # 4. Top words per tag from B
    all_words_with_unk = model.vocab
    with open(outputs_dir / "emission_top_words.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Tag", "Top 1", "Top 2", "Top 3", "Top 4", "Top 5", "P(<UNK>|t)"])
        for ti, tag in enumerate(model.tags):
            row = model.B[ti]
            # Top 5 excluding <UNK> so real words are shown clearly, plus P(<UNK>|t) separately
            known_order = np.argsort(-row[: model.unk_idx])[:5]
            top_strs = [f"{all_words_with_unk[wi]} ({row[wi]:.4f})" for wi in known_order]
            writer.writerow([tag] + top_strs + [f"{row[model.unk_idx]:.6f}"])

    # 5. Full B saved to TSV (sparse-friendly long format or non-zero raw + smoothed, wait: exact full B)
    # Saving tag, word, B(t, w) sorted by tag and probability so full B is preserved cleanly.
    with open(outputs_dir / "emission_full.tsv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["Tag", "Word", "B(t, w)"])
        for ti, tag in enumerate(model.tags):
            row = model.B[ti]
            order = np.argsort(-row)
            for wi in order:
                writer.writerow([tag, all_words_with_unk[wi], f"{row[wi]:.8e}"])


def tune_and_train(
    processed_dir: str | Path = "data/processed",
    model_dir: str | Path = "models",
    outputs_dir: str | Path = "outputs",
    alphas: tuple[float, ...] = (1.0, 0.1, 0.01, 0.001),
    ks: tuple[int, ...] = (1, 2),
) -> tuple[HMMModel, list[dict]]:
    """Grid search (alpha, k) on validation set and save the best HMM model."""
    processed_dir = Path(processed_dir)
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    train_sents = load_sentence_jsonl(processed_dir / "wic_train.jsonl")
    val_sents = load_sentence_jsonl(processed_dir / "wic_val.jsonl")

    tuning_rows: list[dict] = []
    best_model: HMMModel | None = None
    best_acc = -1.0

    for k in ks:
        for alpha in alphas:
            candidate = estimate_hmm(train_sents, alpha=alpha, unk_threshold_k=k)
            metrics = evaluate_model_on_sentences(candidate, val_sents)
            row = {
                "unk_k": k,
                "alpha": alpha,
                "vocab_size_V": candidate.unk_idx,
                "emission_cols": len(candidate.vocab),
                "val_accuracy_pct": round(100.0 * metrics["accuracy"], 3),
                "val_known_acc_pct": round(100.0 * metrics["known_accuracy"], 3),
                "val_unk_acc_pct": round(100.0 * metrics["unk_accuracy"], 3),
                "val_macro_f1_pct": round(100.0 * metrics["macro_f1"], 3),
                "val_unk_tokens": metrics["unk_tokens"],
            }
            tuning_rows.append(row)
            print(
                f"k={k}, alpha={alpha:<5} | |V|={candidate.unk_idx} (cols={len(candidate.vocab)}) | "
                f"Val Acc={row['val_accuracy_pct']:.3f}% "
                f"(Known={row['val_known_acc_pct']:.3f}%, UNK={row['val_unk_acc_pct']:.3f}%) | "
                f"Macro F1={row['val_macro_f1_pct']:.3f}%"
            )
            if metrics["accuracy"] > best_acc:
                best_acc = metrics["accuracy"]
                best_model = candidate

    assert best_model is not None
    with open(outputs_dir / "validation_tuning.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tuning_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tuning_rows)

    best_model.save(model_dir)
    export_hmm_deliverables(best_model, train_sents, outputs_dir)

    print(
        f"\nSelected best model: alpha={best_model.alpha}, k={best_model.unk_threshold_k} "
        f"(Val Acc={100.0 * best_acc:.3f}%)"
    )
    return best_model, tuning_rows


if __name__ == "__main__":
    tune_and_train()
