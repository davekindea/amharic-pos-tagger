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
- Best on validation: **$k = 1$, $\alpha = 0.01$** (`|V| = 12,283` known words, `12,467` emission cols, Val Acc = **85.647%**)
- Heavy smoothing ($\alpha = 1.0$) drops accuracy to `82.263%` by stealing mass from rare lexical emissions

---

## 4. Worked Viterbi Example & Underflow
- Sentence: `አዲስ ፕሮጀክት ተጀመረ ።`
- Output: **`ADJ → N → V → PUNC`** (`log P = -23.6697`)
- **Underflow Demo** (213-token WIC sentence):
  - Raw `float64` product = **`0.0`**
  - Log-space score = **`-1631.9412`**

---

## 5. WIC Test Evaluation & MFT Baseline
| System | Overall | Known | Unknown | Macro F1 |
|---|---:|---:|---:|---:|
| MFT Baseline | 79.579% | **90.746%** | 27.542% | 52.718% |
| Baseline HMM (`<UNK>` only) | 79.683% | 89.789% | 32.586% | 53.785% |
| **Improved HMM (`<UNK>` classes)** | **85.605%** | 89.812% | **65.999%** | **56.127%** |

- Baseline HMM barely beat MFT (`+0.104%`); morphological `<UNK>` classes raise overall accuracy by **`+5.92%`** and double unknown-word accuracy (**`32.6% → 66.0%`**)

---

## 6. Unknown-Word Classes & Ablation (`src/unk_classes.py`)
- **Surface classes**: `<U_PUNC>` (`?`, `(`, `)`), `<U_NUM>` (`2011`), `<U_LATIN>`
- **Affix classes (from train only)**: top 120 prefixes (`<U_Pበ>`, `<U_Pየ>`, …) + top 60 suffixes (`<U_Sና>`, …)
- **Homophone folding**: `ሐ/ኀ→ሀ`, `ሠ→ሰ`, `ዐ→አ`, `ፀ→ጸ`
- **Validation Ablation**: `79.432%` (base) → `80.085%` (+punc/num/latin) → `82.284%` (+suffixes) → **`85.647%`** (+prefixes)

---

## 7. Per-Tag Performance & Top-5 Confusions (WIC Test)
- **Best tags (F1)**: `PUNC` (`1.0000`), `N` (`0.9345`), `PREP` (`0.9042`), `NUMCR` (`0.8857`), `V` (`0.8689`)
- **Worst tags (F1)**: `VPC` (`0.1562`), `UNC` (`0.1739`), `NUMPC`/`PRONPC`/`NUMC` (`0.0000` — sparse support)
- **Top-5 Confusions**:
  1. `VP → NP` (`180`, `11.74%`)
  2. `VP → VREL` (`154`, `10.05%`)
  3. `NP → VP` (`139`, `3.99%`)
  4. `NC → N` (`117`, `24.68%`)
  5. `ADJP → NP` (`114`, `47.30%`)

---

## 8. GPAC Out-of-Domain & Error Analysis
- **Application (600 sents / 10,046 tokens)**: OOV dropped **`41.51% → 39.03%`**
- **Manual Eval (25 sents / 324 tokens)**: Accuracy jumped **`70.68% → 81.17%`** (`92.16%` known, **`62.50%` UNK**); Macro F1 = `63.53%` (21 obs) / `43.03%` (all 31)
- **Next steps**: back-off emissions for known words, trigram transitions, merging WIC multi-word expressions

---

## 9. Live Demo
- **CLI / Presentation**: `python presentation_demo.py --interactive`
- **Streamlit Web App**: `streamlit run app.py` (`http://localhost:8501`)
