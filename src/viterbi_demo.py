"""Task 3 deliverables: Worked Viterbi trace, float64 underflow demo, and sample sentence decoding."""

from __future__ import annotations

import json
from pathlib import Path

from src.hmm import HMMModel
from src.preprocess import load_sentence_jsonl, tokenize_text
from src.viterbi import (
    compute_raw_probability_product,
    viterbi_decode,
    viterbi_decode_with_trace,
)


def run_viterbi_deliverables(
    model_dir: str | Path = "models",
    processed_dir: str | Path = "data/processed",
    outputs_dir: str | Path = "outputs",
) -> dict:
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    model = HMMModel.load(model_dir)

    # 1. Worked example on a short 4-word Amharic sentence
    worked_sentence = ["አዲስ", "ፕሮጀክት", "ተጀመረ", "።"]
    trace = viterbi_decode_with_trace(
        worked_sentence,
        model.tags,
        model.word_to_idx,
        model.unk_idx,
        model.log_pi,
        model.log_A,
        model.log_B,
    )

    # Identify top candidate tags across the 4 steps for compact display alongside full 31-tag trace
    top_tag_indices_set: set[int] = set(trace.predicted_indices)
    for i in range(len(worked_sentence)):
        top_k = list((-trace.V[i]).argsort()[:6])
        top_tag_indices_set.update(top_k)
    focus_indices = sorted(top_tag_indices_set)
    focus_tags = [model.tags[idx] for idx in focus_indices]

    lines: list[str] = []
    lines.append("=== TASK 3 WORKED VITERBI EXAMPLE (FULL 31-TAG MODEL) ===")
    lines.append(f"Sentence: {' '.join(worked_sentence)}")
    lines.append(f"Mapped tokens: {trace.mapped_words}")
    lines.append(f"Predicted tags: {trace.predicted_tags}")
    lines.append(f"Best log probability: {trace.best_log_prob:.6f}\n")

    lines.append("--- Focus tags shown in compact tables (all 31 tags are in JSON) ---")
    lines.append(", ".join(focus_tags) + "\n")

    lines.append("--- Initialisation V_1(t) = log pi(t) + log B(t, w_1) ---")
    w0_idx = model.word_to_idx.get(worked_sentence[0], model.unk_idx)
    for idx in range(len(model.tags)):
        t = model.tags[idx]
        lines.append(
            f"  {t:8s} | pi={model.pi[idx]:.6f} (log={model.log_pi[idx]:9.4f}) "
            f"| B={model.B[idx, w0_idx]:.6e} (log={model.log_B[idx, w0_idx]:9.4f}) "
            f"| V_1={trace.V[0, idx]:10.4f}"
        )

    for step in range(1, len(worked_sentence)):
        wi = model.word_to_idx.get(worked_sentence[step], model.unk_idx)
        lines.append(
            f"\n--- Recursion Step i={step+1}, word='{worked_sentence[step]}' (mapped='{trace.mapped_words[step]}') ---"
        )
        for idx in range(len(model.tags)):
            t = model.tags[idx]
            bp_idx = int(trace.bp[step, idx])
            bp_tag = model.tags[bp_idx]
            lines.append(
                f"  to {t:8s} | best_prev={bp_tag:8s} (V_prev={trace.V[step-1, bp_idx]:9.4f}, "
                f"logA={model.log_A[bp_idx, idx]:8.4f}) | logB={model.log_B[idx, wi]:9.4f} "
                f"| V_{step+1}={trace.V[step, idx]:10.4f}"
            )

    lines.append(
        f"\n--- Termination ---\n  t_{len(worked_sentence)}* = argmax_t V_{len(worked_sentence)}(t) = "
        f"{model.tags[trace.best_last_idx]} (score = {trace.best_log_prob:.6f})"
    )
    lines.append("\n--- Backtracking ---")
    lines.append(f"  i={len(worked_sentence)}: {model.tags[trace.best_last_idx]}")
    for i in range(len(worked_sentence) - 1, 0, -1):
        lines.append(
            f"  i={i}: bp_{i+1}({model.tags[trace.predicted_indices[i]]}) = "
            f"{model.tags[trace.predicted_indices[i-1]]}"
        )
    lines.append(f"\nFinal output sequence: {list(zip(worked_sentence, trace.predicted_tags))}")

    (outputs_dir / "worked_example_trace.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    # Save structured JSON for exact table generation in report
    word_indices = [model.word_to_idx.get(w, model.unk_idx) for w in worked_sentence]
    worked_json = {
        "sentence": worked_sentence,
        "mapped_words": trace.mapped_words,
        "predicted_tags": trace.predicted_tags,
        "best_log_prob": trace.best_log_prob,
        "focus_tags": focus_tags,
        "focus_pi": {model.tags[i]: float(model.pi[i]) for i in focus_indices},
        "focus_log_pi": {model.tags[i]: float(model.log_pi[i]) for i in focus_indices},
        "focus_A": {
            model.tags[i]: {model.tags[j]: float(model.A[i, j]) for j in focus_indices}
            for i in focus_indices
        },
        "focus_B": {
            worked_sentence[pos]: {
                model.tags[i]: float(model.B[i, word_indices[pos]]) for i in focus_indices
            }
            for pos in range(len(worked_sentence))
        },
        "focus_V": [
            {model.tags[i]: float(trace.V[pos, i]) for i in focus_indices}
            for pos in range(len(worked_sentence))
        ],
        "focus_bp": [
            {model.tags[i]: model.tags[int(trace.bp[pos, i])] for i in focus_indices}
            for pos in range(1, len(worked_sentence))
        ],
        "all_tags": model.tags,
        "full_V": trace.V.tolist(),
        "full_bp": trace.bp.tolist(),
    }
    with open(outputs_dir / "worked_example_trace.json", "w", encoding="utf-8") as f:
        json.dump(worked_json, f, ensure_ascii=False, indent=2)

    # 2. Float64 Underflow demonstration on one long sentence (>= 100 tokens -> exact 0.0)
    # Also compute on the longest WIC test sentence for completeness.
    all_sents = load_sentence_jsonl(Path(processed_dir) / "wic_all.jsonl")
    test_sents = load_sentence_jsonl(Path(processed_dir) / "wic_test.jsonl")
    long_sent = max((w for w, _ in all_sents), key=len)
    longest_test_sent = max((w for w, _ in test_sents), key=len)

    mapped_long, _ = model.encode_words(long_sent)
    mapped_longest_test, _ = model.encode_words(longest_test_sent)

    long_pred, long_log_prob, _ = viterbi_decode(
        mapped_long,
        model.tags,
        model.word_to_idx,
        model.unk_idx,
        model.log_pi,
        model.log_A,
        model.log_B,
    )
    raw_prod, log_sum_check = compute_raw_probability_product(
        mapped_long,
        long_pred,
        model.tag_to_idx,
        model.word_to_idx,
        model.unk_idx,
        model.pi,
        model.A,
        model.B,
    )
    test_pred, test_log_prob, _ = viterbi_decode(
        mapped_longest_test,
        model.tags,
        model.word_to_idx,
        model.unk_idx,
        model.log_pi,
        model.log_A,
        model.log_B,
    )
    test_raw_prod, _ = compute_raw_probability_product(
        mapped_longest_test,
        test_pred,
        model.tag_to_idx,
        model.word_to_idx,
        model.unk_idx,
        model.pi,
        model.A,
        model.B,
    )

    # 3. Three+ Amharic sample sentences (including one with an unknown word)
    sample_texts = [
        "ኢትዮጵያ የሰላምና የልማት ሀገር ናት ።",
        "ተማሪዎች በዩኒቨርሲቲው ውስጥ አዲስ የምርምር ስራ ጀመሩ ።",
        "በኳንተም ኮምፒውቲንግ ቴክኖሎጂ አዳዲስ ግኝቶች ተመዝግበዋል ።",
    ]
    sample_outputs = []
    for txt in sample_texts:
        toks = tokenize_text(txt)
        mapped_toks, is_unk = model.encode_words(toks)
        preds, lprob, _ = viterbi_decode(
            mapped_toks,
            model.tags,
            model.word_to_idx,
            model.unk_idx,
            model.log_pi,
            model.log_A,
            model.log_B,
        )
        sample_outputs.append(
            {
                "text": txt,
                "tokens": [
                    {"word": w, "tag": p, "is_unk": u}
                    for w, p, u in zip(toks, preds, is_unk)
                ],
                "log_prob": lprob,
            }
        )

    demo_summary = {
        "worked_example_sentence": " ".join(worked_sentence),
        "worked_example_predicted": list(zip(worked_sentence, trace.predicted_tags)),
        "worked_example_log_prob": trace.best_log_prob,
        "underflow_demo": {
            "sentence_length": len(long_sent),
            "sentence_preview": " ".join(long_sent[:12]) + " ... " + " ".join(long_sent[-6:]),
            "raw_float64_product": raw_prod,
            "log_space_score": long_log_prob,
            "log_sum_verification": log_sum_check,
            "longest_test_sentence_length": len(longest_test_sent),
            "longest_test_raw_float64_product": test_raw_prod,
            "longest_test_log_space_score": test_log_prob,
        },
        "sample_sentences": sample_outputs,
    }
    with open(outputs_dir / "viterbi_demo.json", "w", encoding="utf-8") as f:
        json.dump(demo_summary, f, ensure_ascii=False, indent=2)

    print(f"Underflow demo (n={len(long_sent)} tokens): raw_product={raw_prod} | log_score={long_log_prob:.4f}")
    return demo_summary


if __name__ == "__main__":
    run_viterbi_deliverables()
