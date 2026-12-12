"""Deliverable 10: Interactive live presentation demo of the worked Viterbi example and POS tagger."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.hmm import HMMModel
from src.tagger import DEFAULT_DEMO_SENTENCES, format_tagged_output, tag_sentence


def show_worked_viterbi_example() -> None:
    trace_path = Path("outputs/worked_example_trace.json")
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    words = data["sentence"]
    focus = ["ADJ", "N", "NP", "VP", "V", "PUNC"]

    print("=" * 72)
    print("LIVE DEMO PART 1: WORKED VITERBI EXAMPLE (FROM-SCRATCH LOG SPACE)")
    print("=" * 72)
    print(f"Sentence: {' '.join(words)}\n")

    print("1) Initialisation V_1(t) = log pi(t) + log B(t, w_1)  [w_1 = አዲስ]")
    for t in focus:
        print(f"   {t:<6} pi={data['focus_pi'][t]:.6f}  B={data['focus_B'][words[0]][t]:.6e}  V_1={data['focus_V'][0][t]:8.4f}")

    for step in range(1, len(words)):
        print(f"\n{step+1}) Recursion i={step+1}  [w_{step+1} = {words[step]}]")
        for t in focus:
            print(
                f"   {t:<6} B={data['focus_B'][words[step]][t]:.6e}  "
                f"V_{step+1}={data['focus_V'][step][t]:8.4f}  bp_{step+1}={data['focus_bp'][step-1][t]}"
            )

    print("\n5) Termination & Backtracking")
    print(f"   Best final tag: {data['predicted_tags'][-1]} (log P = {data['best_log_prob']:.4f})")
    print("   Output sequence:", "  ".join(f"{w}/{t}" for w, t in zip(words, data["predicted_tags"])))

    demo_data = json.loads(Path("outputs/viterbi_demo.json").read_text(encoding="utf-8"))
    uf = demo_data["underflow_demo"]
    print(
        f"\n6) Float64 Underflow Demo (n={uf['sentence_length']} tokens): "
        f"raw product = {uf['raw_float64_product']} | log score = {uf['log_space_score']:.4f}"
    )


def show_live_tagger_demo(interactive: bool = False) -> None:
    model = HMMModel.load("models")
    print("\n" + "=" * 72)
    print("LIVE DEMO PART 2: INTEGRATED AMHARIC POS TAGGER (NO RETRAINING)")
    print("=" * 72)

    for idx, sent in enumerate(DEFAULT_DEMO_SENTENCES[:3], start=1):
        tagged, score = tag_sentence(model, sent)
        print(f"\nDemo Sentence {idx}: {sent}")
        print(format_tagged_output(tagged, score))

    if interactive:
        print("\nEnter an Amharic sentence to tag live (or 'quit' to exit):")
        while True:
            try:
                text = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text or text.lower() in {"quit", "exit", "q"}:
                break
            tagged, score = tag_sentence(model, text)
            print(format_tagged_output(tagged, score))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    interactive = "--interactive" in sys.argv
    show_worked_viterbi_example()
    show_live_tagger_demo(interactive=interactive)


if __name__ == "__main__":
    main()
