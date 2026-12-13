# 7-Minute Live Demo Guide (Deliverable 10)

## 1. Setup Before Presenting (1 min)
- Open terminal in `amharic-pos-tagger/` and ensure Streamlit is running:
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app.py
  ```
- Open `http://localhost:8501` in your browser.

## 2. Walkthrough Script (6 min)
1. **Project Aim & Pipeline (1 min)**:
   - Point to the top banner & 4 KPI cards: `WIC (200,489 tokens, 31 tags)` → `HMM (α=0.01, k=1)` → `Log-Space Viterbi` → `WIC Test (85.61%)` & `GPAC (81.17% manual eval)`.
2. **Live POS Tagger — Tab 1 (2 min)**:
   - Select `Custom input...` and paste a sentence with **`?`**, a **number**, and a **rare/new word**, e.g.:
     `በኳንተም ኮምፒውቲንግ 2026 አዳዲስ ግኝቶች ተመዝግበዋል ?`
   - Show how `<UNK>` maps to **`<U_Pበ>`**, **`<U_NUM>`**, and **`<U_PUNC>`** instead of a single generic `<UNK>`.
3. **Worked Viterbi Trace & Underflow — Tab 2 (1.5 min)**:
   - Show `"አዲስ ፕሮጀክት ተጀመረ ።"` → `ADJ → N → V → PUNC` (`log P = -23.6691`).
   - Point out the float64 underflow box: `213` tokens → raw product `0.0` vs. log-space `-1621.83`.
4. **Evaluation & GPAC — Tabs 4 & 5 (1.5 min)**:
   - Show the jump from baseline HMM (`79.68%` WIC / `70.68%` GPAC) to `<UNK>` classes (`85.61%` WIC / `81.17%` GPAC).

## 3. Likely Instructor Questions & Honest Answers
- **Q: Why did the baseline HMM barely beat MFT (`79.68%` vs `79.58%`)?**
  - *A:* On known words, HMM is actually ~0.93% lower than MFT (`89.81%` vs `90.75%`) because smoothed transitions occasionally override lexical priors. The gain comes from unknown words (`32.6% → 66.0%` with `<UNK>` classes).
- **Q: Did you use the test set to design `<UNK>` classes?**
  - *A:* All prefixes (top 120), suffixes (top 60), and $(\alpha, k)$ were chosen on validation (`79.43% → 85.65%`). We also disclose openly in `report.md` that the baseline HMM had already been scored on the test set before adding this extension.
- **Q: How reliable is the GPAC manual evaluation?**
  - *A:* 25 sentences (324 tokens) were annotated by the group (`davekindea`) with no second-annotator agreement check, and ambiguous forms were cross-checked against WIC distributions—both are disclosed as limitations.
