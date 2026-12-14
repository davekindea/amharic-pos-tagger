"""Streamlit Demo Web App: Amharic POS Tagger with First-Order HMM and From-Scratch Viterbi."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.hmm import HMMModel
from src.preprocess import tokenize_text
from src.tagger import DEFAULT_DEMO_SENTENCES
from src.viterbi import viterbi_decode, viterbi_decode_with_trace


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
PROCESSED_DIR = ROOT / "data" / "processed"

st.set_page_config(
    page_title="Amharic HMM + Viterbi POS Tagger",
    page_icon="🇪🇹",
    layout="wide",
)


@st.cache_resource
def get_model() -> HMMModel:
    return HMMModel.load(MODEL_DIR)


@st.cache_data
def load_json(path_str: str) -> dict | list:
    return json.loads((ROOT / path_str).read_text(encoding="utf-8"))


@st.cache_data
def load_csv(path_str: str, sep: str = ",") -> pd.DataFrame:
    return pd.read_csv(ROOT / path_str, sep=sep)


def render_tag_badges(tokens: list[str], tags: list[str], is_unk: list[bool]) -> None:
    """Render inline token/tag badges highlighting <UNK> tokens."""
    badge_html = []
    for tok, tag, unk in zip(tokens, tags, is_unk):
        if tag == "PUNC":
            bg, border, fg = "#eef2f7", "#cbd5e1", "#334155"
        elif unk:
            bg, border, fg = "#fef3c7", "#f59e0b", "#92400e"
        else:
            bg, border, fg = "#e0f2fe", "#0284c7", "#075985"
        unk_note = " &lt;UNK&gt;" if unk else ""
        badge_html.append(
            f"<span style='display:inline-block;margin:4px 5px;padding:6px 10px;"
            f"border-radius:8px;background:{bg};border:1px solid {border};"
            f"color:{fg};font-size:15px;'>"
            f"<b>{tok}</b> <code style='font-size:12px;background:rgba(255,255,255,0.75);"
            f"padding:1px 5px;border-radius:4px;color:{fg};'>{tag}{unk_note}</code>"
            f"</span>"
        )
    st.markdown(
        "<div style='line-height:2.2;padding:8px 0;'>" + "".join(badge_html) + "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    model = get_model()
    prep_summary = load_json("outputs/preprocessing_summary.json")
    wic_eval = load_json("outputs/wic_evaluation_summary.json")
    gpac_app = load_json("outputs/gpac_application_summary.json")
    gpac_eval = load_json("outputs/gpac_manual_eval_results.json")["summary"]
    viterbi_demo = load_json("outputs/viterbi_demo.json")

    st.title("Amharic Part-of-Speech Tagger (First-Order HMM + Viterbi)")
    st.markdown(
        """
        **Project Aim:** Build a fully transparent, supervised first-order **Hidden Markov Model (HMM)**
        POS tagger for **Amharic** trained via Maximum Likelihood Estimation (MLE) + add-$\\alpha$ smoothing
        on the annotated **WIC** news corpus, decode sentences in log space using a **from-scratch Viterbi**
        implementation, benchmark against a **Most-Frequent-Tag (MFT)** baseline, and evaluate out-of-domain
        generalisation on the unannotated **GPAC** corpus.
        """
    )

    st.info(
        "**Fixed Pipeline:** Preprocess WIC (`80/10/10` article split) → Estimate $\\pi, A, B$ & tune $(\\alpha, k)$ on validation → "
        "Log-space Viterbi decoding → WIC test evaluation & MFT baseline → GPAC application & manual evaluation → Error analysis"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "WIC Corpus (31 Tags)",
        f"{prep_summary['total_tokens']:,} tokens",
        f"{prep_summary['total_sentences']:,} sentences / {prep_summary['total_articles']:,} articles",
    )
    c2.metric(
        "Tuned HMM Hyperparameters",
        f"α = {model.alpha}, k = {model.unk_threshold_k}",
        f"|V| = {model.unk_idx:,} known (+{len(model.vocab) - model.unk_idx} UNK classes)",
    )
    c3.metric(
        "WIC Test Accuracy (HMM)",
        f"{wic_eval['hmm']['overall_accuracy']:.2f}%",
        f"+{wic_eval['hmm']['unknown_accuracy'] - wic_eval['mft_baseline']['unknown_accuracy']:.2f}% on UNK vs MFT",
    )
    c4.metric(
        "GPAC Out-of-Domain",
        f"{gpac_app['sentences_extracted']} auto-tagged",
        f"{gpac_eval['accuracy_pct']:.2f}% manual eval ({gpac_app['unknown_rate_pct']:.1f}% OOV)",
    )

    tabs = st.tabs(
        [
            "1. Live POS Tagger",
            "2. Viterbi Trace & Underflow",
            "3. WIC Data & HMM Params",
            "4. WIC Evaluation & Baseline",
            "5. GPAC & Error Analysis",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Live Interactive POS Tagger (Task 4)
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Interactive Amharic POS Tagger (Task 4)")
        st.caption(
            "Loads pre-trained parameters from `models/hmm_params.npz` (no retraining), "
            "tokenises using Task 1 rules, decodes via from-scratch log-space Viterbi, and flags `<UNK>` tokens."
        )

        col_l, col_r = st.columns([2, 1])
        with col_l:
            preset = st.selectbox(
                "Choose a non-WIC sample sentence or write your own below:",
                ["Custom input..."] + DEFAULT_DEMO_SENTENCES,
                index=1,
            )
            default_text = DEFAULT_DEMO_SENTENCES[0] if preset == "Custom input..." else preset
            sentence_input = st.text_area("Amharic sentence:", value=default_text, height=90)
        with col_r:
            st.markdown("**Legend**")
            st.markdown("- Blue badge: `KNOWN` word in training vocabulary $V$")
            st.markdown("- Amber badge: `<UNK>` out-of-vocabulary word")
            st.markdown("- Grey badge: `PUNC` punctuation token")

        tokens = tokenize_text(sentence_input)
        if tokens:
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
            render_tag_badges(tokens, pred_tags, is_unk)

            rows = []
            for tok, m_tok, tag, unk in zip(tokens, mapped_tokens, pred_tags, is_unk):
                ti = model.tag_to_idx[tag]
                wi = model.word_to_idx.get(m_tok, model.unk_idx)
                rows.append(
                    {
                        "Word": tok,
                        "Predicted POS Tag": tag,
                        "Vocab Status": m_tok if unk else "KNOWN",
                        "Emission P(w | tag)": f"{model.B[ti, wi]:.6e}",
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.success(
                f"Decoded {len(tokens)} tokens ({sum(is_unk)} `<UNK>`) | "
                f"Log-space Viterbi path score $\\log P(W, \\hat{{T}}) = {log_prob:.4f}$"
            )
        else:
            st.warning("Enter an Amharic sentence above to tag.")

    # ------------------------------------------------------------------
    # TAB 2: Worked Viterbi Example & Underflow Demo (Task 3)
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("From-Scratch Log-Space Viterbi Trace & Float64 Underflow (Task 3)")
        st.markdown(
            "Complexity: **$O(n \\cdot |T|^2)$ time** and **$O(n \\cdot |T|)$ memory**, with "
            "initialisation, recursion + backpointers, termination, and backtracking clearly separated in `src/viterbi.py`."
        )

        uf = viterbi_demo["underflow_demo"]
        ucol1, ucol2 = st.columns(2)
        ucol1.error(
            f"**Raw Float64 Product (n={uf['sentence_length']} tokens):** `{uf['raw_float64_product']}` "
            f"(underflows below $10^{{-308}}$!)"
        )
        ucol2.success(
            f"**Log-Space Viterbi Score (n={uf['sentence_length']} tokens):** `{uf['log_space_score']:.4f}` "
            f"(longest test sentence n={uf['longest_test_sentence_length']}: raw=`{uf['longest_test_raw_float64_product']:.3e}`, "
            f"log=`{uf['longest_test_log_space_score']:.4f}`)"
        )

        st.divider()
        st.markdown("### Interactive Worked Viterbi Trace")
        trace_input = st.text_input(
            "Sentence to trace step-by-step (default is the required worked example):",
            value="አዲስ ፕሮጀክት ተጀመረ ።",
        )
        trace_tokens = tokenize_text(trace_input)
        if 1 <= len(trace_tokens) <= 10:
            mapped_trace_tokens, _ = model.encode_words(trace_tokens)
            trace = viterbi_decode_with_trace(
                mapped_trace_tokens,
                model.tags,
                model.word_to_idx,
                model.unk_idx,
                model.log_pi,
                model.log_A,
                model.log_B,
            )
            focus_set = set(trace.predicted_indices)
            for pos in range(len(trace_tokens)):
                focus_set.update((-trace.V[pos]).argsort()[:5].tolist())
            focus_indices = sorted(focus_set)
            focus_tags = [model.tags[i] for i in focus_indices]

            st.write(
                "**Output Sequence:**",
                " → ".join(f"`{w}/{t}`" for w, t in zip(trace.words, trace.predicted_tags)),
                f"| **Best log-score:** `{trace.best_log_prob:.4f}`",
            )

            # V matrix & backpointer matrix tables
            v_df = pd.DataFrame(
                {f"i={p+1} ({w})": [round(float(trace.V[p, idx]), 4) for idx in focus_indices]
                 for p, w in enumerate(trace.mapped_words)},
                index=focus_tags,
            )
            bp_df = pd.DataFrame(
                {f"bp_{p+1} ({trace.mapped_words[p]})": [model.tags[int(trace.bp[p, idx])] for idx in focus_indices]
                 for p in range(1, len(trace_tokens))},
                index=focus_tags,
            )

            vc1, vc2 = st.columns(2)
            with vc1:
                st.markdown("**Viterbi Log-Score Matrix $V_i(t)$ (focus tags)**")
                st.dataframe(v_df, width="stretch")
            with vc2:
                st.markdown("**Backpointer Matrix $bp_i(t)$ (maximising $t'$)**")
                if not bp_df.empty:
                    st.dataframe(bp_df, width="stretch")

            # Backtrack steps
            bt_steps = [f"Termination: $t_{len(trace_tokens)}^* = \\text{{{trace.predicted_tags[-1]}}}$"]
            for i in range(len(trace_tokens) - 1, 0, -1):
                bt_steps.append(
                    f"$t_{i}^* = bp_{i+1}(\\text{{{trace.predicted_tags[i]}}}) = \\text{{{trace.predicted_tags[i-1]}}}$"
                )
            st.markdown("**Backtracking:** " + "  |  ".join(bt_steps))
        else:
            st.warning("Please enter between 1 and 10 tokens for the step-by-step matrix view.")

    # ------------------------------------------------------------------
    # TAB 3: WIC Corpus & HMM Parameters (Tasks 1 & 2)
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("WIC Preprocessing, Split & Parameter Estimation (Tasks 1 & 2)")
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("**Article-Level 80 / 10 / 10 Split (`seed = 42`)**")
            st.dataframe(load_csv("outputs/subset_summary.csv"), width="stretch", hide_index=True)
            st.markdown("**Logged Preprocessing Decisions & Counts**")
            st.dataframe(load_csv("outputs/preprocessing_decisions.csv"), width="stretch", hide_index=True)
        with sc2:
            st.markdown("**Validation Grid Search ($k \\in \\{1, 2\\}$, $\\alpha \\in \\{1, 0.1, 0.01, 0.001\\}$)**")
            tuning_df = load_csv("outputs/validation_tuning.csv")
            st.dataframe(tuning_df, width="stretch", hide_index=True)
            chart_df = tuning_df.pivot(index="alpha", columns="unk_k", values="val_accuracy_pct")
            chart_df.columns = [f"k={c}" for c in chart_df.columns]
            st.line_chart(chart_df)

        st.divider()
        pc1, pc2 = st.columns([1, 1.3])
        with pc1:
            st.markdown("**Initial Probabilities $\\pi(t)$ & Top Emitted Words $B(t, w)$**")
            st.dataframe(load_csv("outputs/pi_table.csv").head(15), width="stretch", hide_index=True)
            st.dataframe(load_csv("outputs/emission_top_words.csv").head(15), width="stretch", hide_index=True)
        with pc2:
            st.markdown("**Transition Probability Matrix $A(t' \\to t)$ Heatmap**")
            st.image(str(OUTPUTS_DIR / "transition_heatmap.png"), width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: WIC Test Evaluation & MFT Baseline (Task 5)
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("WIC Test Set Evaluation & Most-Frequent-Tag Baseline (Task 5)")
        base_df = load_csv("outputs/baseline_comparison.csv")
        st.dataframe(base_df, width="stretch", hide_index=True)

        ec1, ec2 = st.columns([1, 1.2])
        with ec1:
            st.markdown("**Top 5 Most Frequent Confusions**")
            st.dataframe(load_csv("outputs/wic_top5_confusions.csv"), width="stretch", hide_index=True)
            st.markdown("**Per-Tag Precision, Recall & F1 (31 WIC Tags)**")
            st.dataframe(load_csv("outputs/wic_per_tag_metrics.csv"), width="stretch", hide_index=True)
        with ec2:
            st.markdown("**Row-Normalised Confusion Matrix**")
            st.image(str(OUTPUTS_DIR / "wic_confusion_matrix.png"), width="stretch")

    # ------------------------------------------------------------------
    # TAB 5: GPAC Application, Manual Eval & Error Analysis (Tasks 6 & 7)
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("GPAC Out-of-Domain Application vs. Manual Evaluation (Task 6)")
        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown("**A. Application (600 Unannotated GPAC Sentences)**")
            st.write(
                f"- Sentences tagged: **{gpac_app['sentences_extracted']}** ({gpac_app['total_tokens']:,} tokens)\n"
                f"- Unknown tokens: **{gpac_app['unknown_tokens']:,} ({gpac_app['unknown_rate_pct']:.2f}%)**"
            )
            dom_df = pd.DataFrame(
                [
                    {"Domain Slice": k, **v}
                    for k, v in gpac_app["domain_oov_breakdown"].items()
                ]
            )
            st.dataframe(dom_df, width="stretch", hide_index=True)
        with gc2:
            st.markdown("**B. Manual Evaluation (25 Annotated GPAC Sentences)**")
            st.write(
                f"- Manual tokens: **{gpac_eval['manual_tokens']}** (OOV: **{gpac_eval['unknown_rate_pct']:.2f}%**)\n"
                f"- Overall accuracy: **{gpac_eval['accuracy_pct']:.3f}%**\n"
                f"- Known-word accuracy: **{gpac_eval['known_accuracy_pct']:.3f}%** | "
                f"Unknown-word accuracy: **{gpac_eval['unknown_accuracy_pct']:.3f}%**\n"
                f"- Macro F1 (observed 21 tags): **{gpac_eval['macro_f1_observed_tags_pct']:.3f}%**"
            )
            auto_preview = load_csv("outputs/gpac_auto_tagged.tsv", sep="\t").head(40)
            st.markdown("**Sample Auto-Tagged GPAC Output (`outputs/gpac_auto_tagged.tsv`)**")
            st.dataframe(auto_preview, width="stretch", hide_index=True, height=220)

        st.divider()
        st.subheader("Error Analysis Explorer (Task 7)")
        err_data = load_json("outputs/error_analysis_examples.json")
        cause_map = {
            "1_ambiguous_known_words": "1. Ambiguous known words (context-dependent)",
            "2_unknown_morphological_words": "2. Unknown words (rich Amharic morphology)",
            "3_domain_shift_gpac": "3. Domain shift (WIC news → GPAC)",
            "4_rare_tags": "4. Rare tags with few training examples",
            "5_first_order_context_limit": "5. First-order Markov limit",
            "6_tokenisation_preprocessing_effects": "6. Tokenisation & preprocessing effects",
        }
        chosen_key = st.selectbox(
            "Inspect mined error examples by cause:",
            list(cause_map.keys()),
            format_func=lambda k: cause_map[k],
        )
        st.dataframe(pd.DataFrame(err_data[chosen_key]), width="stretch", hide_index=True)

        st.markdown(
            """
            **Concrete Improvement Suggestions:**
            1. **Amharic homophone & punctuation normalisation** (`ሐ/ኀ→ሀ`, `ሠ→ሰ`, `ዐ→አ`, `ፀ→ጸ`, `፡፡→።`, tagging `?`/`(`/`)` as `PUNC`).
            2. **Affix-aware `<UNK>` classes** (prefix/suffix buckets such as `የ-`, `በ-`, `ለ-`, `እንደ-`, `-ና`, `-ም`, `-ዎች`, digits).
            3. **Second-order (trigram) HMM** with deleted interpolation to capture longer clause dependencies.
            4. **Morphological segmentation or discriminative models** (CRFs, BiLSTM-CRF, or Amharic Transformer encoders).
            """
        )


if __name__ == "__main__":
    main()
