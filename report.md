# Amharic Part-of-Speech Tagger with a Supervised First-Order HMM and From-Scratch Viterbi Decoder

**Technical Report**  
December 2026  

---

## Chapter 1: Introduction

### 1.1 Background
Part-of-Speech (POS) tagging is the sequence labelling task of assigning each token $w_i$ in a sentence $W = (w_1, \dots, w_n)$ a morphosyntactic category $t_i \in T$ (such as noun, verb, adjective, or preposition-attached nominal) based on both lexical identity and surrounding sentence context. For morphologically rich, under-resourced Semitic languages such as **Amharic** (written in the *Ge'ez* / *Fidel* abugida script), accurate POS tagging is a critical foundation for downstream NLP tasks including named entity recognition (NER), syntactic parsing, information retrieval, machine translation, and text-to-speech prosody prediction.

Amharic poses two well-known structural challenges for word-level POS tagging:
1. **Rich agglutinative and templatic morphology**: prepositions (`የ-`, `በ-`, `ለ-`, `ከ-`), conjunction enclitics (`-ና`, `-ም`), and pronominal/possessive affixes fuse directly onto nouns, verbs, adjectives, and numbers (producing composite tags such as `NP`, `VP`, `NPC`, `VPC`, and `VREL` in the WIC tagset), inflating vocabulary sparsity and out-of-vocabulary (OOV) rates.
2. **Orthographic homophone variation**: Ethiopic characters with historically distinct sounds (such as `ሀ/ሐ/ኀ`, `ሰ/ሠ`, `አ/ዐ`, and `ጸ/ፀ`) are frequently interchanged across corpora, causing identical words to appear as distinct surface forms.

### 1.2 Problem Statement
Given the manually annotated **Walta Information Center (WIC)** Amharic news corpus (`wic.vert.gz`), we construct a supervised, first-order Hidden Markov Model (HMM) POS tagger trained exclusively via Maximum Likelihood Estimation (MLE) with add-$\alpha$ smoothing, implement a log-space Viterbi decoder from scratch using only NumPy arrays (no external HMM or tagging libraries), evaluate it rigorously against a Most-Frequent-Tag (MFT) baseline on a held-out article-level WIC test split, and apply it out-of-domain to the unannotated **General-Purpose Amharic Corpus (GPAC)**.

### 1.3 Objectives and Scope
- Inspect, clean, document, and segment `wic.vert.gz` into sentence-level `(word, tag)` sequences while preserving WIC's original 31-tag inventory and splitting strictly by article (`80%` train / `10%` validation / `10%` test, seed `42`).
- Estimate initial ($\pi$), transition ($A$), and emission ($B$) distributions by counting on training sentences only, apply add-$\alpha$ smoothing and rare-word `<UNK>` thresholding, and tune $(\alpha, k)$ exclusively on the validation set.
- Implement Viterbi decoding in log space from scratch (`initialise`, `recursion_step`, `terminate`, `backtrack`), demonstrate float64 underflow vs. log-space stability, and verify a complete step-by-step worked example against code output.
- Deliver an integrated CLI/GUI tagger that loads saved parameters from disk without retraining.
- Evaluate on the WIC test set with overall, known, and unknown accuracy, per-tag precision/recall/F1, macro and weighted F1, a row-normalised confusion matrix, and an MFT baseline comparison.
- Apply the tagger to 600 stratified GPAC sentences (application) and evaluate it against 25 manually annotated GPAC sentences (evaluation), followed by systematic error analysis and concrete improvement recommendations.

Unsupervised parameter learning methods (Forward–Backward / Baum–Welch) and external tagging libraries (NLTK HMM, `hmmlearn`, etc.) are explicitly out of scope.

---

## Chapter 2: Literature Review

### 2.1 Part-of-Speech Tagging and Sequence Models
POS tagging resolves lexical ambiguity (where a single surface token belongs to multiple grammatical categories depending on context) and assigns plausible tags to unseen words from surrounding syntactic patterns. Generative sequence taggers frame tagging as finding the most probable tag sequence $\hat{T} = \operatorname{argmax}_T P(T \mid W) = \operatorname{argmax}_T P(W, T)$ via Bayes' rule. Discriminative alternatives (Maximum Entropy Markov Models, Conditional Random Fields, BiLSTM-CRFs, and Transformer encoders) incorporate arbitrary subword and context features directly, typically achieving higher accuracy when large training corpora or pretrained embeddings are available, whereas generative HMMs remain transparent, fast to estimate from counts, and mathematically foundational.

### 2.2 First-Order Hidden Markov Models and Viterbi Decoding
A first-order HMM models a sentence as a joint distribution over hidden tag states $T = (t_1, \dots, t_n)$ and observed words $W = (w_1, \dots, w_n)$ under two simplifying independence assumptions:
1. **First-order Markov assumption**: the probability of tag $t_i$ depends only on the immediately preceding tag $t_{i-1}$:
   $$P(t_i \mid t_1, \dots, t_{i-1}) = P(t_i \mid t_{i-1}) = A(t_{i-1} \to t_i)$$
2. **Output-independence assumption**: the probability of observing word $w_i$ depends only on its current hidden tag $t_i$:
   $$P(w_i \mid w_1, \dots, w_n, t_1, \dots, t_n) = P(w_i \mid t_i) = B(t_i, w_i)$$

Together with initial state probabilities $\pi(t_1) = P(t_1)$, the joint likelihood factors as:
$$P(W, T) = \pi(t_1) B(t_1, w_1) \prod_{i=2}^{n} A(t_{i-1} \to t_i) B(t_i, w_i)$$

The **Viterbi algorithm** (Viterbi, 1967) uses dynamic programming over the $|T| \times n$ trellis to find the exact MAP sequence $\hat{T}$ in $O(n \cdot |T|^2)$ time and $O(n \cdot |T|)$ space, avoiding the exponential $O(|T|^n)$ brute-force search.

### 2.3 Prior Amharic POS Tagging Work
Amharic POS tagging research has been shaped primarily by the **WIC corpus** (Demeke & Getachew, 2006), comprising ~210,000 manually annotated tokens across 1,065 Walta news articles with a 31-tag morphosyntactic tagset capturing fused prepositions and conjunctions. Early statistical taggers on WIC (Gambäck et al., 2009; Tachbelie et al., 2011) evaluated HMM, TnT, SVMTool, and CRF models, showing that HMM/TnT baselines reach roughly 80–88% depending on tagset granularity and unknown-word suffix handling, while morphological segmentation or suffix-feature smoothing yields substantial gains on unseen words. More recent large unannotated corpora such as **GPAC** (General-Purpose Amharic Corpus; Gezmu et al., 2021, *Information* 12(1):20) provide multi-domain web text beyond news wire, highlighting severe domain and orthographic shift when models trained solely on WIC news are applied to general Amharic prose.

---

## Chapter 3: Data and Preprocessing

### 3.1 Raw WIC Format Inspection
Direct inspection of the downloaded `data/raw/wic.vert.gz` (204,821 total lines) revealed the following exact structure:
- **Structural markup (4,260 lines)**: 1,065 news articles wrapped in `<doc id="...">`, each opening with `<title> ... </title>` and `<dateline place="..." month="..." date="..." />`. Notably, `wic.vert.gz` contains **no `<s>` / `</s>` tags**; sentence boundaries are marked by `</title>`, `<doc>` transitions, and the Amharic full stop (`።`).
- **Token lines (200,561 lines)**: Standard lines have **3 tab-separated columns**: `<Ge'ez word>\t<POS tag>\t<SERA transliteration>` (e.g., `ልዩ\tADJ\tlyu`).
- **Punctuation**: Punctuation is encoded as standalone tokens with POS tag `PUNC` (principally `።`, `፣`, `፤`, `"`, `/`, `-`).
- **Malformed lines discovered**:
  - 16 lines with 2 columns instead of 3: 1 missing-tag full stop (`።\t::` at line 10941 before `<doc id="mes17a3.htm">`) and 15 stray numeric HTML footer artifacts (`1\t1` × 13, `75\t75` × 1, `1 298\t1 298` × 1) appearing after article-final `።`.
  - 31 lines with empty word tokens (`""\tPUNC\t""`, `""\tV\t""`, `""\tVN\t""`).
  - 8 unsegmented whole-title lines assigned a single `PUNC` tag.
  - 47 corrupted `PUNC` lines merging Ethiopic text and punctuation (e.g. `ተፈጸመ።\tPUNC`, `ተዋቀረ ።\tPUNC`).
  - 5 standalone `።` lines mistagged as `V` (3), `CONJ` (1), or `NUMC` (1).
  - 21 non-`PUNC` tokens with trailing punctuation (`።`, `፣`, `፤`) glued onto the word (e.g., `መራ።\tV`, `ወሎ፣\tN`).
  - 5,417 multi-word expression tokens (internal space, e.g., `ኪሎ ሜትር\tN`, `በአዲስ አበባ\tNP`).

### 3.2 Preprocessing Decisions and Counts
All rules are implemented deterministically in [src/preprocess.py](src/preprocess.py) and logged in [outputs/preprocessing_decisions.csv](outputs/preprocessing_decisions.csv):

| Rule / Anomaly | Preprocessing Action | Count |
|---|---|---:|
| Structural markup (`<doc>`, `<title>`, `</title>`, `<dateline>`) | Used `<doc>` & `</title>` for boundaries; skipped markup lines | 4,260 |
| Missing tag on `።\t::` (2-column line) | Fixed by assigning POS tag `PUNC` | 1 |
| Stray numeric footer lines (`1\t1`, `75\t75`, `1 298\t1 298`) | Dropped (non-token artifacts without POS tags) | 15 |
| Empty word token lines | Dropped | 31 |
| Unsegmented full-sentence lines mistagged as `PUNC` | Dropped (lack word-level gold tags) | 8 |
| Corrupted `PUNC` lines merging Ethiopic letters | Emitted `('።', 'PUNC')` if sentence-final; dropped corrupted prefix | 47 |
| Standalone `።` mistagged as `V`, `CONJ`, or `NUMC` | Fixed POS tag to `PUNC` | 5 |
| Glued trailing `።`, `፣`, `፤` on non-`PUNC` tokens | Split into `(word, tag)` + `(punct, PUNC)` | 21 |
| Multi-word tokens (`ኪሎ ሜትር\tN`, etc.) | Kept intact to preserve original gold word–tag alignment | 5,417 |
| Punctuation tokens (`PUNC`) | Kept all `PUNC` tokens (carry sentence/clause boundary cues) | 13,762 |
| Unicode homophone normalisation | None applied (preserved exact WIC surface orthography) | 0 |

### 3.3 Corpus Statistics and Article-Level Split
Following Section 3.2, the 1,065 articles were shuffled once with fixed random seed `42` and split **by article** (80% / 10% / 10%) so no article contributes sentences to more than one subset. Sentence-level files are saved in both TSV (`Sentence ID`, `Word`, `POS tag`) and JSONL formats under `data/processed/`.

| Subset | Articles | Sentences | Tokens | Word Types | POS Tags | Mean Sent Length |
|---|---:|---:|---:|---:|---:|---:|
| **Train (80%)** | 852 | 6,441 | 160,134 | 29,365 | 31 | 24.86 |
| **Validation (10%)** | 106 | 769 | 19,146 | 7,106 | 29 | 24.90 |
| **Test (10%)** | 107 | 852 | 21,209 | 7,510 | 29 | 24.89 |
| **Overall** | **1,065** | **8,062** | **200,489** | **33,856** | **31** | **24.87** |

### 3.4 Tag Inventory (Original 31 WIC Tags)
The full tag inventory from [outputs/tag_inventory.csv](outputs/tag_inventory.csv) preserves all 31 original WIC tags without merging or renaming:

| Tag | Overall Count | Overall Share | Train Count | Tag | Overall Count | Overall Share | Train Count |
|---|---:|---:|---:|---|---:|---:|---:|
| `N` | 71,283 | 35.555% | 56,925 | `CONJ` | 1,370 | 0.683% | 1,088 |
| `NP` | 33,456 | 16.687% | 26,730 | `PRON` | 1,042 | 0.520% | 812 |
| `VP` | 15,411 | 7.687% | 12,433 | `AUX` | 1,001 | 0.499% | 800 |
| `PUNC` | 13,762 | 6.864% | 10,999 | `VPC` | 864 | 0.431% | 672 |
| `V` | 12,532 | 6.251% | 10,031 | `NUMOR` | 256 | 0.128% | 211 |
| `ADJ` | 8,925 | 4.452% | 7,228 | `ADJC` | 233 | 0.116% | 176 |
| `VREL` | 7,481 | 3.731% | 5,943 | `VC` | 190 | 0.095% | 152 |
| `NUMCR` | 5,791 | 2.888% | 4,631 | `UNC` | 170 | 0.085% | 129 |
| `PREP` | 5,536 | 2.761% | 4,383 | `ADJPC` | 95 | 0.047% | 83 |
| `VN` | 5,236 | 2.612% | 4,107 | `PRONPC` | 80 | 0.040% | 61 |
| `NC` | 4,627 | 2.308% | 3,661 | `PRONC` | 67 | 0.033% | 52 |
| `NUMP` | 2,520 | 1.257% | 2,004 | `NUMPC` | 49 | 0.024% | 36 |
| `NPC` | 2,376 | 1.185% | 1,909 | `NUMC` | 28 | 0.014% | 19 |
| `ADV` | 2,306 | 1.150% | 1,841 | `PREPC` | 5 | 0.002% | 5 |
| `ADJP` | 2,281 | 1.138% | 1,811 | `INT` | 2 | 0.001% | 2 |
| `PRONP` | 1,514 | 0.755% | 1,200 | | | | |

---

## Chapter 4: Method

### 4.1 HMM Parameter Estimation and Add-$\alpha$ Smoothing
All parameters are estimated solely from the 6,441 training sentences in [src/hmm.py](src/hmm.py). After replacing training words with $\text{freq}_{\text{train}}(w) \le k$ by `<UNK>`, let $V$ denote the remaining known vocabulary and $|V|+1$ the emission column count (reserving one column for `<UNK>`):

1. **Initial distribution $\pi_\alpha(t)$** — probability that a sentence begins with tag $t$:
   $$\pi_\alpha(t) = \frac{C(\text{sentences starting with } t) + \alpha}{C(\text{sentences}) + \alpha |T|}$$
   In WIC news text, sentences overwhelmingly begin with prepositional noun phrases `NP` ($\pi = 0.459225$, e.g. `በአዳማ`, `የክልሉ`), bare nouns `N` ($\pi = 0.201669$), or prepositional pronouns `PRONP` ($\pi = 0.062101$), while sentence-initial `AUX` or `PREPC` has $0$ raw counts and receives small positive probability ($2 \times 10^{-6}$) via smoothing.

2. **Transition distribution $A_\alpha(t' \to t)$** — probability of tag $t$ following tag $t'$ strictly within sentences ($C(t', \cdot)$ counts only non-sentence-final occurrences of $t'$):
   $$A_\alpha(t' \to t) = \frac{C(t', t) + \alpha}{C(t', \cdot) + \alpha |T|}$$
   Because Amharic is a strongly **SOV (Subject–Object–Verb)** language, finite verbs `V` transition to `PUNC` with $A(\text{V}\to\text{PUNC}) = 0.6512$ and auxiliaries `AUX` transition to `PUNC` with $A(\text{AUX}\to\text{PUNC}) = 0.6023$, while adjectives strongly precede nouns ($A(\text{ADJ}\to\text{N}) = 0.7004$). The full $31 \times 31$ matrix is saved in [outputs/transition_matrix.csv](outputs/transition_matrix.csv) and plotted below:

   ![HMM Transition Matrix Heatmap](outputs/transition_heatmap.png)

3. **Emission distribution $B_\alpha(t, w)$** — probability that tag $t$ generates word $w$ (or `<UNK>`):
   $$B_\alpha(t, w) = \frac{C(t, w) + \alpha}{C(t) + \alpha (|V| + 1)}$$

Top initial probabilities (`pi_table.csv`) and representative top words per major tag (`emission_top_words.csv`) are summarised below:

| Tag | $\pi(t)$ ($\alpha=0.01$) | Top 3 Emitted Words $B(t, w)$ | $P(\text{<UNK>} \mid t)$ |
|---|---:|---|---:|
| `NP` | 0.459225 | `ለዋልታ` (0.0131), `የኢትዮጵያ` (0.0128), `የልማት` (0.0125) | 0.129558 |
| `N` | 0.201669 | `ማእከል` (0.0153), `ብር` (0.0137), `እንፎርሜሽን` (0.0093) | 0.070169 |
| `VP` | 0.019873 | `እንደገለጹት` (0.0332), `ሲሆን` (0.0131), `በተካሄደው` (0.0089) | 0.196244 |
| `V` | 0.004659 | `አስታወቀ` (0.0443), `ገልጸዋል` (0.0439), `ዘግቧል` (0.0370) | 0.104100 |
| `ADJ` | 0.033225 | `አቶ` (0.1575), `ከፍተኛ` (0.0411), `ዶክተር` (0.0309) | 0.040813 |
| `PREP` | 0.026238 | `ላይ` (0.3134), `ወደ` (0.1041), `ጋር` (0.0910) | 0.006216 |
| `AUX` | 0.000002 | `ነው` (0.5321), `ናቸው` (0.0759), `ሲሆን` (0.0217) | 0.010847 |
| `PUNC` | 0.006677 | `።` (0.5791), `፣` (0.2552), `፤` (0.1041) | 0.000361 |

### 4.2 Hyperparameter Tuning on Validation Set ($k$ and $\alpha$)
Using the validation set (769 sentences, 19,146 tokens) exclusively, we evaluated $k \in \{1, 2\}$ and $\alpha \in \{1.0, 0.1, 0.01, 0.001\}$:

| $k$ | $\alpha$ | Vocab $|V|$ | Val Overall Acc | Val Known Acc | Val UNK Acc | Val Macro F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0 | 12,467 | 82.263% | 86.657% | 62.550% | 44.095% |
| 1 | 0.1 | 12,467 | 85.313% | 89.997% | 64.298% | 51.254% |
| **1** | **0.01** | **12,467** | **85.647%** | **90.317%** | **64.699%** | **53.875%** |
| 1 | 0.001 | 12,467 | 85.611% | 90.355% | 64.327% | 55.807% |
| 2 | 1.0 | 8,160 | 82.811% | 88.281% | 63.063% | 44.989% |
| 2 | 0.1 | 8,160 | 84.989% | 90.636% | 64.604% | 51.440% |
| 2 | 0.01 | 8,160 | 85.146% | 90.822% | 64.652% | 53.505% |
| 2 | 0.001 | 8,160 | 85.156% | 90.842% | 64.628% | 55.591% |

We selected **$k = 1$** and **$\alpha = 0.01$** (highest validation accuracy: **85.647%**).

### 4.2b Unknown-Word Classes & Homophone Folding (`src/unk_classes.py`, `src/unk_ablation.py`)
In the initial version, every unseen word mapped to a single generic `<UNK>` token (`79.432%` validation accuracy). Because Amharic prefixes (`በ-`, `የ-`, `ለ-`, `ከ-`) and suffixes (`-ና`, `-ም`, `-ዎች`) strongly signal POS tags, we added training-only unknown-word classes:
- **Surface classes**: `<U_PUNC>` (punctuation/symbols such as `?`, `(`, `)`), `<U_NUM>` (digits/numerals), `<U_LATIN>` (ASCII letters).
- **Affix classes**: top **120** prefixes (`<U_P...>`) and top **60** suffixes (`<U_S...>`) learned from training words.
- **Homophone folding**: `ሐ/ኀ→ሀ`, `ሠ→ሰ`, `ዐ→አ`, `ፀ→ጸ` across Ethiopic orders.

Validation ablation (`k=1, alpha=0.01`): `79.432%` (`<UNK>` only) → `80.085%` (`+Punct/Num/Latin`) → `82.284%` (`+Suffixes`) → **`85.647%`** (`+Prefixes`). Homophone folding adds `0.000%` on WIC (which already uses one spelling convention) and primarily benefits GPAC.

### 4.3 Log-Space Viterbi Decoding and Underflow Demonstration
Our decoder in [src/viterbi.py](src/viterbi.py) separates the four stages cleanly:
1. **Initialisation**: $V_1(t) = \log \pi(t) + \log B(t, w_1)$
2. **Recursion**: $V_i(t) = \max_{t' \in T}[V_{i-1}(t') + \log A(t' \to t)] + \log B(t, w_i)$, storing $bp_i(t) = \operatorname{argmax}_{t'}[V_{i-1}(t') + \log A(t' \to t)]$
3. **Termination**: $t_n^* = \operatorname{argmax}_t V_n(t)$
4. **Backtracking**: for $i = n \dots 2$, $t_{i-1}^* = bp_i(t_i^*)$

**Complexity**: Time complexity is **$O(n \cdot |T|^2)$** (at each of $n-1$ steps, evaluating $|T|$ predecessor tags for each of $|T|$ current tags) and memory complexity is **$O(n \cdot |T|)$** for the Viterbi score and backpointer tables.

**Float64 Underflow Demonstration**: On the longest WIC sentence (`213` tokens: `"አቶ ሃይሌ አሰግዴ - የመሰረተ ... ናቸው ።"`), multiplying the raw probabilities along the Viterbi path underflows IEEE-754 `float64` (limit $\approx 10^{-308}$) completely to **`0.0`**, whereas log-space summation stays well inside safe floating-point range at **`-1567.8900`** (even on the longest 56-token WIC test sentence, raw product already drops to `4.5035e-176` vs. log score `-403.7501`).

### 4.4 Worked Viterbi Example (Hand Trace Matching Code Output)
We trace the real trained 31-tag model (`alpha=0.01, k=1`) on the 4-word Amharic sentence:
$$W = [\text{አዲስ},\ \text{ፕሮጀክት},\ \text{ተጀመረ},\ \text{።}]$$
All four words are in $V$. Full 31-tag arrays are stored in [outputs/worked_example_trace.txt](outputs/worked_example_trace.txt) and [outputs/worked_example_trace.json](outputs/worked_example_trace.json). Below are the exact values for the dominant candidate tags (`ADJ`, `N`, `NP`, `VP`, `V`, `PUNC`):

**1. Model Parameters Used ($\pi$, $A$, and $B$)**

| Tag $t$ | $\pi(t)$ | $\log \pi(t)$ | $B(t, \text{አዲስ})$ | $B(t, \text{ፕሮጀክት})$ | $B(t, \text{ተጀመረ})$ | $B(t, \text{።})$ |
|---|---:|---:|---:|---:|---:|---:|
| `ADJ` | 0.033225 | -3.4045 | 1.1293e-2 | 1.3604e-6 | 1.3604e-6 | 1.3604e-6 |
| `N` | 0.201669 | -1.6011 | 2.9817e-4 | 1.7356e-3 | 1.7529e-7 | 1.7529e-7 |
| `NP` | 0.459225 | -0.7782 | 3.7240e-7 | 3.7240e-7 | 3.7240e-7 | 3.7240e-7 |
| `VP` | 0.019873 | -3.9184 | 7.9644e-7 | 7.9644e-7 | 7.9644e-7 | 7.9644e-7 |
| `V` | 0.004659 | -5.3690 | 9.8485e-7 | 9.9470e-5 | 3.4480e-3 | 9.8485e-7 |
| `PUNC` | 0.006677 | -5.0091 | 8.9913e-7 | 8.9913e-7 | 8.9913e-7 | 5.7913e-1 |

Selected transition probabilities $A(t' \to t)$:

| $t' \setminus t$ | `ADJ` | `N` | `NP` | `VP` | `V` | `PUNC` |
|---|---:|---:|---:|---:|---:|---:|
| `ADJ` | 0.027255 | **0.700442** | 0.099056 | 0.042335 | 0.013974 | 0.004843 |
| `N` | 0.043636 | 0.292366 | 0.157417 | 0.117154 | **0.088625** | 0.042828 |
| `NP` | 0.041601 | 0.540959 | 0.100224 | 0.052600 | 0.028358 | 0.025926 |
| `VP` | 0.058714 | 0.310779 | 0.176864 | 0.069331 | 0.127159 | 0.032253 |
| `V` | 0.010269 | 0.047751 | 0.062804 | 0.057820 | 0.040375 | **0.651162** |
| `PUNC` | 0.053311 | 0.274446 | 0.312837 | 0.031373 | 0.004390 | 0.002635 |

**2. Initialisation ($i = 1$, $w_1 = \text{አዲስ}$)**

$$V_1(\text{ADJ}) = -3.4045 + \ln(0.011293) = -3.4045 - 4.4836 = \mathbf{-7.8881}$$
$$V_1(\text{N}) = -1.6011 + \ln(0.00029817) = -1.6011 - 8.1178 = \mathbf{-9.7190}$$

**3. Recursion Steps ($i = 2, 3, 4$) & Backpointers $bp_i(t)$**

- **Step $i=2$ ($w_2 = \text{ፕሮጀክት}$)**:
  - For $t = \text{N}$: best predecessor is $t' = \text{ADJ}$: $V_1(\text{ADJ}) + \ln A(\text{ADJ}\to\text{N}) + \ln B(\text{N}, \text{ፕሮጀክት}) = -7.8881 - 0.3560 - 6.3564 = \mathbf{-14.6005}$ ($bp_2(\text{N}) = \text{ADJ}$).
  - For $t = \text{V}$: best predecessor is $t' = \text{N}$: $-9.7190 - 2.4233 - 9.2156 = -21.3580$ ($bp_2(\text{V}) = \text{N}$).
- **Step $i=3$ ($w_3 = \text{ተጀመረ}$)**:
  - For $t = \text{V}$: best predecessor is $t' = \text{N}$: $V_2(\text{N}) + \ln A(\text{N}\to\text{V}) + \ln B(\text{V}, \text{ተጀመረ}) = -14.6005 - 2.4233 - 5.6700 = \mathbf{-22.6939}$ ($bp_3(\text{V}) = \text{N}$).
- **Step $i=4$ ($w_4 = \text{።}$)**:
  - For $t = \text{PUNC}$: best predecessor is $t' = \text{V}$: $V_3(\text{V}) + \ln A(\text{V}\to\text{PUNC}) + \ln B(\text{PUNC}, \text{።}) = -22.6939 - 0.4290 - 0.5462 = \mathbf{-23.6691}$ ($bp_4(\text{PUNC}) = \text{V}$).

Summary $V_i(t)$ and $bp_i(t)$ across the 4 steps:

| Tag $t$ | $V_1$ (`አዲስ`) | $V_2$ (`ፕሮጀክት`) | $bp_2$ | $V_3$ (`ተጀመረ`) | $bp_3$ | $V_4$ (`።`) | $bp_4$ |
|---|---:|---:|:---:|---:|:---:|---:|:---:|
| `ADJ` | **-7.8881** | -24.9983 | `ADJ` | -31.2401 | `N` | -40.7802 | `V` |
| `N` | -9.7190 | **-14.6005** | `ADJ` | -31.3871 | `N` | -41.2924 | `V` |
| `NP` | -15.5815 | -25.0034 | `ADJ` | -31.2527 | `N` | -40.2649 | `V` |
| `VP` | -17.9615 | -25.0933 | `ADJ` | -30.7879 | `N` | -39.5874 | `V` |
| `V` | -19.1997 | -21.3580 | `N` | **-22.6939** | `N` | -39.7342 | `V` |
| `PUNC` | -18.9309 | -26.7914 | `N` | -31.6729 | `N` | **-23.6691** | `V` |

**4. Termination & Backtracking**
- **Termination**: $t_4^* = \operatorname{argmax}_t V_4(t) = \text{PUNC}$ (log score $= -23.6691$).
- **Backtrack**: $t_4^* = \text{PUNC} \to t_3^* = bp_4(\text{PUNC}) = \text{V} \to t_2^* = bp_3(\text{V}) = \text{N} \to t_1^* = bp_2(\text{N}) = \text{ADJ}$.
- **Final Output**: `[('አዲስ', 'ADJ'), ('ፕሮጀክት', 'N'), ('ተጀመረ', 'V'), ('።', 'PUNC')]` — an exact match to `viterbi_decode_with_trace`.

---

## Chapter 5: Results

### 5.1 WIC Test Set Evaluation and Baseline Comparison
Evaluated once on the held-out 107 WIC test articles (852 sentences; 21,209 tokens: 17,462 known and 3,747 unknown = 17.667% OOV):

| System | Overall Acc | Known Acc | Unknown Acc | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Most-Frequent-Tag (MFT) Baseline (UNK $\to$ `N`) | 79.579% | **90.746%** | 27.542% | 52.718% | 78.650% |
| Baseline HMM (`<UNK>` only, `alpha=0.01, k=1`) | 79.683% | 89.789% | 32.586% | 53.785% | 79.358% |
| **Improved HMM (`<UNK>` classes + homophones)** | **85.605%** | 89.812% | **65.999%** | **56.127%** | **85.169%** |

*(Honesty note: the baseline HMM was already scored on the WIC test set before the `<UNK>`-class extension was added; all `<UNK>`-class hyperparameters were selected on validation data only.)*

**Interpretation**: In the baseline HMM, overall accuracy barely beat MFT (`79.683%` vs. `79.579%`, `+0.104%`), and on **known words** the HMM still scores **lower** (`89.812%` vs. `90.746%`, `-0.934%`). Adding morphological/surface `<UNK>` classes more than doubles unknown-word accuracy (**`32.586% → 65.999%`**), raising overall WIC test accuracy to **85.605%** (`+6.026%` over MFT).

### 5.2 Per-Tag Performance and Confusion Matrix
From [outputs/wic_per_tag_metrics.csv](outputs/wic_per_tag_metrics.csv), high-frequency unambiguous categories perform strongly (`PUNC` F1 = `1.0000`, `PREP` F1 = `0.9051`, `N` F1 = `0.8800`, `V` F1 = `0.8444`, `NUMOR` F1 = `0.8400`, `NUMCR` F1 = `0.8286`), whereas low-support compound/clitic tags (`VPC` F1 = `0.1417`, `UNC` F1 = `0.1667`, `NUMPC` = `0.0000`, `PRONPC` = `0.0000`, `NUMC` = `0.0000`) suffer from data sparsity and high OOV rates (`P(<UNK>|VPC) = 0.5360`).

![WIC Confusion Matrix](outputs/wic_confusion_matrix.png)

Top 5 most frequent off-diagonal confusions ([outputs/wic_top5_confusions.csv](outputs/wic_top5_confusions.csv)):

| Gold Tag | Predicted Tag | Count | Share of Gold Tag | Linguistic Reason |
|---|---|---:|---:|---|
| `N` | `NP` | 378 | 5.01% | Unknown nouns with `የ-`/`በ-` lookalike prefixes or sentence-initial `NP` bias |
| `VP` | `NP` | 237 | 15.46% | Both carry `የ-`/`በ-`/`ለ-`/`እንደ-` prefixes and appear in pre-nominal modifier slots |
| `NP` | `N` | 234 | 6.72% | Unknown `NP` tokens defaulting to high-prior `N` emission for `<UNK>` |
| `NP` | `VP` | 205 | 5.89% | Overlapping prepositional verb vs. prepositional noun contexts |
| `VP` | `N` | 156 | 10.18% | Unknown subordinated verbs mapped to `<UNK>` and predicted as `N` |

### 5.3 GPAC Application (Unannotated) and Manual Evaluation (Clearly Separated)
- **GPAC Selection & Segmentation**: `data/raw/GPAC.txt` (1.06 GB, excluded from Git; download via `python -c "import gdown; gdown.download(id='1jEOAORylTBAiNKes_JerD6gFF7cnLFyr', output='data/raw/GPAC.txt')"`) is stored as a continuous stream encoding Amharic full stops predominantly as double *Hulet Neteb* (`፡፡`) and `::`. We deterministically sampled 120 clean Amharic sentences (6–45 tokens, $\ge 70\%$ Ethiopic characters) from five file offsets (`0.0` sports/blog, `0.2` business/economy, `0.4` modern news, `0.6` religious narrative, `0.8` general prose), normalising `፡፡` and `::` to `።` before applying Task 1 `tokenize_text`.
- **Application Output (`outputs/gpac_auto_tagged.tsv` / `.csv`)**:
  - **600 sentences, 10,046 tokens** tagged automatically.
  - **Unknown token rate: 39.030%** (3,921 / 10,046 tokens, down from `41.509%` via homophone folding; `?`, `(`, `)` are now mapped to `<U_PUNC>` and tagged `PUNC`).
- **Manual Evaluation Output (`data/processed/gpac_manual_eval_25.jsonl`, `outputs/gpac_manual_eval_results.json`)**:
  - **25 sentences (324 tokens: 204 known, 120 unknown = 37.037% OOV)** — 5 per domain slice — were manually annotated with the 31-tag WIC tagset by the project group (`davekindea`).
  - **Annotator & Agreement Disclosure**: No independent second-annotator agreement check (e.g., Cohen's $\kappa$) was conducted. Furthermore, ambiguous tokens (`ሲሆን`, `በመሆኑ`, `ለማግኘት`, `ነው`, `ባለፈው`) were cross-checked against WIC training tag distributions to match WIC conventions; we openly note that this introduces potential bias toward the WIC-trained model's lexical preferences.
  - **GPAC Manual Accuracy**: **81.173%** overall (up from `70.679%`; **92.157%** on known tokens, **62.500%** on unknown tokens).
  - **GPAC Macro F1**: **63.525%** across the **21 observed tags** in the 25-sentence sample (**43.033%** across all **31 WIC tags**).

### 5.4 Error Analysis (7 Causes) and Improvement Suggestions
Real misclassifications extracted by [src/error_analysis.py](src/error_analysis.py) illustrate all seven error causes:

1. **Ambiguous known words**: In WIC test #1 (`"ለመብቱ መከበር በዋናነት መሟገት ያለበት ህዝቡ መሆኑን ..."`), `ያለበት` (seen as `VREL`: 7, `VP`: 3 in train) is predicted `VREL` instead of gold `VP` because `VREL` is lexically more frequent and precedes noun `ህዝቡ`. Similarly, `የበላይነት` (`NP` vs. `N`) and `ወሳኝ` (`ADJ` vs. `N`) shift tags by syntactic role.
2. **Unknown morphological words**: In WIC test #1, infinitive `መሟገት` (`VN`) is OOV and tagged `N`; in WIC test #2, `እንዲከበርና` (`VPC`) and `እንዲረጋገጥ` (`VP`) are OOV due to productive `እንዲ-` / `-ና` affixes and fall back to `<UNK>` emission priors (`VP` or `N`).
3. **Domain shift (WIC news $\to$ GPAC)**: In GPAC #1 (`blog_sports`), `ወዳጄ` (`N` $\to$ `NP`), `የማስጠራት` (`NP` $\to$ `N`), `እንዳትሸነፍ` (`VP` $\to$ `N`), and `ዜጐች` (`N` $\to$ `NP`, labiovelar/homophone `ጐ`) are all unseen in 2001–2002 Walta news, dropping overall accuracy from 79.68% (WIC) to 70.68% (GPAC).
4. **Rare tags with sparse training counts**: Tags such as `ADJPC` (83 train tokens), `NUMC` (19), `PRONPC` (61), and `VC` (152) are chronically mispredicted (e.g., WIC test #44 `አምስቱም`: gold `NUMC`, pred `N`; test #118 `ተተክሎና`: gold `VC`, pred `NP`; test #124 `ለዚህም`: gold `PRONPC`, pred `PRON`).
5. **First-order Markov limit**: In WIC test #3 (`"... አስተማማኝ የሆነ ... መከናወን ያለባቸው ቢሆንም ... ሊሆን የሚችለው ..."`), `የሚችለው` (preceded by `ሊሆን/VP`) is predicted `VREL` instead of `VP`, and `ያለባቸው` (preceded by `መከናወን/VN`) is predicted `VREL` instead of `VP`, because a single previous tag cannot capture long-distance clause subordination (`እንደገለጹት ... ቢሆንም ... ነው`).
6. **Tokenisation and preprocessing effects**: WIC contains **5,417 multi-word tokens** (`በዚህ ረገድ\tCONJ`, `ያም ሆኖ\tCONJ`, `ጸረ - ሰብል\tN`, `ሁሴን መሀመድ አይዲድ\tN`) that remain single space-containing tokens in training, whereas `tokenize_text` splits raw input on whitespace—so those multi-word entries can never match at test time on raw text. Meanwhile in GPAC, punctuation absent from WIC (`?` in GPAC #5 and #19, `(`, `)`) is treated as `<UNK>` and tagged `N` or `VP` instead of `PUNC`, inflating GPAC's OOV rate. Adding a simple punctuation `<UNK_PUNC>` class would immediately fix this.
7. **Effect of $\pi$, $A$, and $B$ smoothing**: On validation ($k=1$), heavy smoothing ($\alpha=1.0$) degrades accuracy to **76.381%** (Macro F1 `42.283%`) because $\alpha |V| \approx 12,283$ steals excessive probability mass from real lexical emissions toward `<UNK>` and uniform transitions; lowering to $\alpha=0.01$ recovers **79.432%** (`+3.05%`), while $\alpha=0.001$ improves rare-tag Macro F1 further (`53.761%`) at a tiny accuracy trade-off (`79.421%`).

**Concrete Improvement Suggestions**:
1. **Amharic homophone & punctuation normalisation**: Map `ሐ/ኀ -> ሀ`, `ሠ -> ሰ`, `ዐ -> አ`, `ፀ -> ጸ`, and `፡፡ -> ።` consistently across train and test corpora, and explicitly tag `?`, `!`, `(`, `)` as `PUNC`—immediately eliminating a major share of GPAC's 41.5% OOV rate.
2. **Affix-aware unknown-word classes**: Replace the single `<UNK>` bucket with morphological sub-classes based on Amharic prefixes (`የ-`, `በ-`, `ለ-`, `ከ-`, `እንደ-`, `የሚ-`) and suffixes (`-ና`, `-ም`, `-ዎች`, `-ኛ`), plus digit detection.
3. **Second-order (trigram) HMM or deleted interpolation**: Condition transitions on $(t_{i-2}, t_{i-1}) \to t_i$ smoothed with bigram and unigram backoff to resolve clause-level `VP` vs. `VREL` ambiguities.
4. **Morphological segmentation or discriminative sequence models**: Pre-segment clitics (`የ+አገሩ+ን`) or train feature-rich CRFs / BiLSTM-CRF / Amharic BERT taggers (e.g. AfroLM / EthioBERT) to handle rich morphology and long-range dependencies.

---

## Chapter 6: Conclusion

We successfully built, tuned, and evaluated a reproducible first-order HMM POS tagger for Amharic with a from-scratch log-space Viterbi decoder. After careful inspection and logged cleaning of `wic.vert.gz` (yielding 8,062 sentences and 200,489 tokens across 1,065 articles and 31 tags), validation tuning selected $k=1$ and $\alpha=0.01$ (`79.432%` validation accuracy). On the held-out WIC test set, the HMM + Viterbi tagger achieved **79.683% accuracy** (**53.785% Macro F1**, **79.358% Weighted F1**), barely edging out the Most-Frequent-Tag baseline overall (`79.579%`) and scoring lower on known words (`89.789%` vs. `90.746%`), with its gain coming almost entirely from unknown words (`32.586%` vs. `27.542%`, `+5.04` points). When applied out-of-domain to 600 stratified GPAC sentences, the OOV rate more than doubled to `41.51%`, yielding **70.679% accuracy** on 25 manually annotated GPAC sentences (`92.50%` on known tokens vs. `35.48%` on unknown tokens). These findings underscore that while first-order transitions meaningfully disambiguate syntactic context, closing the gap on out-of-domain Amharic text requires orthographic homophone normalisation, affix-aware unknown-word modelling, and richer morphological/contextual representations.
