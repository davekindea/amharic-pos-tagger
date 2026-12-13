# Amharic POS Tagger with First-Order HMM and From-Scratch Viterbi

Supervised first-order Hidden Markov Model (HMM) part-of-speech tagger for Amharic trained on the **Walta Information Center (WIC)** corpus, decoded in log space using a from-scratch NumPy Viterbi implementation, evaluated against a Most-Frequent-Tag (MFT) baseline, and applied out-of-domain to the **General-Purpose Amharic Corpus (GPAC)**.

## Project Structure

```text
.
├── run_all.py                   # Single-command full reproducible pipeline
├── requirements.txt
├── README.md
├── report.md                    # Complete technical report (Chapters 1–6)
├── src/
│   ├── preprocess.py            # Task 1: WIC parsing, cleaning, tokenisation, 80/10/10 article split
│   ├── hmm.py                   # Task 2: MLE + add-alpha smoothing, <UNK> handling, val tuning
│   ├── viterbi.py               # Task 3: From-scratch log-space Viterbi decoder & trace
│   ├── viterbi_demo.py          # Task 3: Worked example trace, float64 underflow demo, sample outputs
│   ├── tagger.py                # Task 4: CLI + Tkinter GUI POS tagger (loads saved parameters)
│   ├── evaluate.py              # Task 5: WIC test evaluation, confusion matrix, MFT baseline
│   ├── gpac_pipeline.py         # Task 6: GPAC 600-sentence application & 25-sentence manual eval
│   └── error_analysis.py        # Task 7: Systematic error extraction across WIC & GPAC
├── data/
│   ├── raw/
│   │   ├── wic.vert.gz          # Raw WIC vertical corpus
│   │   └── GPAC.txt             # Excluded from Git (1.06 GB); download command below
│   └── processed/
│       ├── wic_all.{tsv,jsonl}
│       ├── wic_train.{tsv,jsonl}
│       ├── wic_val.{tsv,jsonl}
│       ├── wic_test.{tsv,jsonl}
│       └── gpac_manual_eval_25.{tsv,jsonl}
├── models/
│   ├── hmm_params.npz           # Saved smoothed pi, A, B and log-space matrices
│   └── hmm_meta.json            # Tagset, vocabulary V, alpha, k
└── outputs/                     # All generated tables, heatmaps, predictions, and demos
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Datasets

- `data/raw/wic.vert.gz` is included in the repository (`https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz`).
- `data/raw/GPAC.txt` (1.06 GB, excluded via `.gitignore` due to GitHub's 100 MB limit) can be downloaded with:
  ```powershell
  python -c "import gdown; gdown.download(id='1jEOAORylTBAiNKes_JerD6gFF7cnLFyr', output='data/raw/GPAC.txt')"
  ```

## Reproducibility (One-Command Retraining & Evaluation)

Run the entire pipeline from raw corpus preprocessing through parameter tuning, Viterbi demos, WIC test evaluation, GPAC tagging, and error analysis (fixed random seed `42`):

```powershell
python run_all.py
```

## Task 4 — Using the Integrated POS Tagger

The tagger loads pre-trained parameters from `models/` without retraining and applies the exact Task 1 tokenisation rules:

```powershell
# Tag a single Amharic sentence
python -m src.tagger --sentence "ጠቅላይ ሚኒስትሩ ከአፍሪካ ህብረት መሪዎች ጋር ተወያዩ ።"

# Run the 5-sentence non-WIC demonstration
python -m src.tagger --demo

# Tag sentences from a file (one sentence per line)
python -m src.tagger --file sentences.txt

# Interactive CLI REPL
python -m src.tagger

# Optional Tkinter GUI
python -m src.tagger --gui

# Streamlit Web Demo App (shows project aim, live tagger, Viterbi trace, evaluation & GPAC)
streamlit run app.py
```

## Deliverable 10 — Live Presentation Demo

Run the worked Viterbi hand-trace walkthrough, float64 underflow comparison, and live POS tagger demo together:

```powershell
python presentation_demo.py
# Or with live audience input prompt at the end:
python presentation_demo.py --interactive
```

## Key Results Summary

| Benchmark / System | Overall Acc | Known Acc | Unknown Acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| WIC Test — Most-Frequent-Tag (MFT) Baseline | 79.579% | **90.746%** | 27.542% | 52.718% | 78.650% |
| WIC Test — Baseline HMM (`<UNK>` only, `alpha=0.01, k=1`) | 79.683% | 89.789% | 32.586% | 53.785% | 79.358% |
| **WIC Test — Improved HMM (`<UNK>` classes + homophones)** | **85.605%** | 89.812% | **65.999%** | **56.127%** | **85.169%** |
| GPAC Manual Eval (25 sents, 324 tokens, 37.04% OOV) | **81.173%** | 92.157% | **62.500%** | 63.525% (21 obs) / 43.033% (all 31) | — |
