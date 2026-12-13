"""Single reproducible pipeline script: retrains from raw corpus and reproduces every reported metric."""

from __future__ import annotations

import json
from pathlib import Path

from src.preprocess import RANDOM_SEED, run_preprocessing
from src.hmm import tune_and_train
from src.viterbi_demo import run_viterbi_deliverables
from src.tagger import run_demo
from src.evaluate import run_evaluation
from src.gpac_pipeline import evaluate_manual_gpac, run_gpac_application
from src.error_analysis import run_error_analysis
from src.unk_ablation import run_unk_ablation


def main() -> None:
    print("=== Step 1: Preprocessing WIC (seed =", RANDOM_SEED, ") ===")
    prep_summary = run_preprocessing(seed=RANDOM_SEED)
    print(
        f"Preprocessed {prep_summary['total_articles']} articles, "
        f"{prep_summary['total_sentences']} sentences, {prep_summary['total_tokens']} tokens."
    )

    print("\n=== Step 2: HMM Parameter Estimation & Validation Tuning ===")
    best_model, _ = tune_and_train()
    run_unk_ablation()

    print("\n=== Step 3: Viterbi Worked Example & Underflow Demo ===")
    run_viterbi_deliverables()

    print("\n=== Step 4: Integrated Tagger Demo (5 non-WIC sentences) ===")
    run_demo(best_model)

    print("\n=== Step 5: WIC Test Set Evaluation & MFT Baseline ===")
    run_evaluation()

    print("\n=== Step 6: GPAC Application (600 sentences) & Manual Evaluation (25 sentences) ===")
    if Path("data/raw/GPAC.txt").exists():
        run_gpac_application()
    else:
        print(
            "Skipping raw GPAC extraction (data/raw/GPAC.txt not found; "
            "download via gdown id=1jEOAORylTBAiNKes_JerD6gFF7cnLFyr)."
        )
    if Path("data/processed/gpac_manual_eval_25.jsonl").exists():
        evaluate_manual_gpac()

    print("\n=== Step 7: Error Analysis Extraction ===")
    run_error_analysis()

    print("\nAll deliverables generated cleanly in data/processed/, models/, and outputs/.")


if __name__ == "__main__":
    main()
