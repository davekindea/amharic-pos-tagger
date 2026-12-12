---
title: Amharic POS Tagger with HMM and Viterbi
author: davekindea
---

# Amharic POS Tagger with First-Order HMM & Viterbi
**NLP Assignment-2 (Group) — December 2026**

- Supervised first-order Hidden Markov Model (HMM) trained on **WIC**
- From-scratch **log-space Viterbi** decoder (NumPy only)
- Evaluated against **Most-Frequent-Tag (MFT)** baseline
- Applied out-of-domain to **GPAC**

---

## 1. Project Workflow & Aim
1. **Preprocess WIC**: inspect `wic.vert.gz`, clean anomalies, split **by article** (`80/10/10`, seed `42`)
2. **Estimate HMM**: count $\pi, A, B$ on train only; add-$\alpha$ smoothing & `<UNK>` threshold $k$
3. **Viterbi Decoder**: log-space DP ($O(n|T|^2)$ time, $O(n|T|)$ space) + worked trace
4. **Integrate Tagger**: CLI, Tkinter GUI, and Streamlit web demo (`app.py`)
5. **Evaluate**: WIC test set + MFT baseline comparison
6. **GPAC & Error Analysis**: 600 auto-tagged + 25 manually evaluated sentences

---

## 2. WIC Corpus & Preprocessing
- **Raw**: 204,821 lines, 1,065 articles, 31 original POS tags
- **Cleaned**: **8,062 sentences**, **200,489 tokens** (mean length `24.87`)
- **Logged fixes**: 1 missing-tag `።`, 15 numeric footers dropped, 31 empty tokens dropped, 5 mistagged `።` fixed, 21 glued punctuation split
- **Split (by article)**:
  - Train: 852 articles / 6,441 sents / 160,134 tokens
  - Val: 106 articles / 769 sents / 19,146 tokens
  - Test: 107 articles / 852 sents / 21,209 tokens

---

## 3. HMM Parameter Tuning (Validation)
- Grid search over $k \in \{1, 2\}$ and $\alpha \in \{1.0, 0.1, 0.01, 0.001\}$
- Best on validation: **$k = 1$, $\alpha = 0.01$** (`|V| = 12,283`, Val Acc = **79.432%**)
- Heavy smoothing ($\alpha = 1.0$) drops accuracy to `76.381%` by stealing mass from rare lexical emissions

---

## 4. Worked Viterbi Example & Underflow
- Sentence: `አዲስ ፕሮጀክት ተጀመረ ።`
- Output: **`ADJ → N → V → PUNC`** (`log P = -23.6691`)
- **Underflow Demo** (213-token WIC sentence):
  - Raw `float64` product = **`0.0`**
  - Log-space score = **`-1567.8900`**

---

## 5. WIC Test Evaluation & MFT Baseline
| System | Overall | Known | Unknown | Macro F1 |
|---|---:|---:|---:|---:|
| MFT Baseline | 79.579% | **90.746%** | 27.542% | 52.718% |
| **HMM + Viterbi** | **79.683%** | 89.789% | **32.586%** | **53.785%** |

- Overall gain is small (`+0.104%`); HMM is slightly worse on known words (`-0.957%`)
- Gain comes almost entirely from **unknown words (`+5.044%`)**

---

## 6. Per-Tag Performance & Top-5 Confusions (WIC Test)
- **Best tags (F1)**: `PUNC` (`1.0000`), `PREP` (`0.9051`), `N` (`0.8800`), `V` (`0.8444`), `NUMOR` (`0.8400`)
- **Worst tags (F1)**: `VPC` (`0.1417`), `UNC` (`0.1667`), `NUMPC`/`PRONPC`/`NUMC` (`0.0000` — sparse support)
- **Top-5 Confusions**:
  1. `N → NP` (`378`, `5.01%`)
  2. `VP → NP` (`237`, `15.46%`)
  3. `NP → N` (`234`, `6.72%`)
  4. `NP → VP` (`205`, `5.89%`)
  5. `VP → N` (`156`, `10.18%`)

---

## 7. GPAC Out-of-Domain & Error Analysis
- **Application (600 sents / 10,046 tokens)**: **41.51% OOV** (`?`, `(`, `)`, homophones `ዓ/አ`, `ሠ/ሰ`)
- **Manual Eval (25 sents / 324 tokens)**: **70.68% Acc** (`92.50%` known, `35.48%` UNK); Macro F1 = `54.73%` (21 observed) / `37.07%` (all 31)
- **Key Fixes**: homophone & `፡፡→።` normalisation, `<UNK_PUNC>` / affix-aware `<UNK>` classes, 2nd-order HMM or CRF/BiLSTM-CRF

---

## 8. Live Demo
- **CLI / Presentation**: `python presentation_demo.py --interactive`
- **Streamlit Web App**: `streamlit run app.py` (`http://localhost:8501`)
