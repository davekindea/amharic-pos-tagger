"""Task 4: Integrated Amharic POS tagger CLI (and optional Tkinter GUI)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.hmm import HMMModel
from src.preprocess import tokenize_text
from src.viterbi import viterbi_decode


DEFAULT_DEMO_SENTENCES = [
    "ጠቅላይ ሚኒስትሩ ከአፍሪካ ህብረት መሪዎች ጋር ተወያዩ ።",
    "በአዲስ አበባ ዩኒቨርሲቲ የሰው ሰራሽ አስተውሎት ስልጠና ተሰጠ ።",
    "ኢትዮጵያ በቡና ምርት ከአለም ታዋቂ ሀገራት አንዷ ናት ።",
    "አርሶ አደሮቹ ዘመናዊ የመስኖ ግብርና ዘዴዎችን እየተጠቀሙ ነው ።",
    "ወጣቶች በዲጂታል ኢኮኖሚና በስራ ፈጠራ ዘርፍ ተሰማርተዋል ።",
]


def tag_sentence(model: HMMModel, sentence: str) -> tuple[list[tuple[str, str, bool]], float]:
    """Tokenise an Amharic sentence using Task 1 rules and decode with Viterbi."""
    tokens = tokenize_text(sentence)
    if not tokens:
        return [], 0.0
    mapped_tokens, is_unk = model.encode_words(tokens)
    pred_tags, log_prob, _ = viterbi_decode(
        mapped_tokens,
        model.tags,
        model.word_to_idx,
        model.unk_idx,
        model.log_pi,
        model.log_A,
        model.log_B,
    )
    return list(zip(tokens, pred_tags, is_unk)), log_prob


def format_tagged_output(tagged: list[tuple[str, str, bool]], log_prob: float) -> str:
    if not tagged:
        return "(empty input)"
    lines = [f"{'Word':<24} {'Tag':<10} {'Vocab Status'}", "-" * 48]
    for word, tag, is_unk in tagged:
        status = "<UNK>" if is_unk else "KNOWN"
        lines.append(f"{word:<24} {tag:<10} {status}")
    lines.append("-" * 48)
    lines.append(f"Log-space Viterbi score: {log_prob:.4f}")
    return "\n".join(lines)


def run_demo(model: HMMModel, out_path: str | Path = "outputs/task4_tagger_demo.txt") -> str:
    blocks: list[str] = ["=== TASK 4: INTEGRATED TAGGER DEMONSTRATION (5 SENTENCES NOT IN WIC) ===\n"]
    for idx, sent in enumerate(DEFAULT_DEMO_SENTENCES, start=1):
        tagged, lprob = tag_sentence(model, sent)
        blocks.append(f"Sentence {idx}: {sent}")
        blocks.append(format_tagged_output(tagged, lprob))
        blocks.append("")
    report_text = "\n".join(blocks)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(report_text, encoding="utf-8")
    return report_text


def launch_gui(model: HMMModel) -> None:
    """Launch a simple Tkinter desktop GUI for interactive Amharic POS tagging."""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Amharic HMM POS Tagger (Viterbi)")
    root.geometry("760x520")

    frm = ttk.Frame(root, padding=12)
    frm.pack(fill=tk.BOTH, expand=True)

    ttk.Label(frm, text="Enter an Amharic sentence:", font=("Segoe UI", 11, "bold")).pack(anchor="w")
    input_box = tk.Text(frm, height=4, font=("Nyala", 13))
    input_box.pack(fill=tk.X, pady=(4, 8))
    input_box.insert("1.0", DEFAULT_DEMO_SENTENCES[0])

    output_box = tk.Text(frm, height=18, font=("Consolas", 11))
    output_box.pack(fill=tk.BOTH, expand=True, pady=(8, 4))

    def on_tag() -> None:
        text = input_box.get("1.0", tk.END).strip()
        tagged, lprob = tag_sentence(model, text)
        output_box.delete("1.0", tk.END)
        output_box.insert("1.0", format_tagged_output(tagged, lprob))

    ttk.Button(frm, text="Tag Sentence (Viterbi)", command=on_tag).pack(anchor="w")
    on_tag()
    root.mainloop()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Amharic HMM + Viterbi POS Tagger (loads pre-trained parameters from disk)."
    )
    parser.add_argument("--model-dir", default="models", help="Directory containing saved HMM parameters.")
    parser.add_argument("--sentence", "-s", type=str, help="Tag a single Amharic sentence.")
    parser.add_argument("--file", "-f", type=str, help="Tag sentences from a text file (one per line).")
    parser.add_argument("--demo", action="store_true", help="Run demonstration on 5 sample sentences not in WIC.")
    parser.add_argument("--gui", action="store_true", help="Launch Tkinter GUI.")
    args = parser.parse_args()

    model = HMMModel.load(args.model_dir)

    if args.gui:
        launch_gui(model)
        return

    if args.demo:
        print(run_demo(model))
        return

    if args.sentence:
        tagged, lprob = tag_sentence(model, args.sentence)
        print(format_tagged_output(tagged, lprob))
        return

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            tagged, lprob = tag_sentence(model, line)
            print(f"[{idx}] {line}")
            print(format_tagged_output(tagged, lprob))
            print()
        return

    # Interactive CLI mode
    print("Amharic HMM POS Tagger loaded (no retraining). Enter an Amharic sentence (or 'quit' to exit):")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line.lower() in {"quit", "exit", "q"}:
            break
        tagged, lprob = tag_sentence(model, line)
        print(format_tagged_output(tagged, lprob))


if __name__ == "__main__":
    main()
