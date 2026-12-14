"""Streamlit App: Amharic POS Tagger (First-Order HMM + Viterbi)."""

from __future__ import annotations

import html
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

st.set_page_config(
    page_title="Amharic POS Tagger",
    page_icon="🇪🇹",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.65rem;
    }
    .tag-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 10px 0 14px 0;
    }
    .tag-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 11px;
        border-radius: 8px;
        font-size: 15px;
        line-height: 1.3;
    }
    .tag-code {
        font-size: 12px;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 5px;
        background: rgba(255, 255, 255, 0.85);
    }
    .legend-line {
        font-size: 13px;
        opacity: 0.85;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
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
    """Render token/tag chips highlighting unknown words."""
    chips = []
    for tok, tag, unk in zip(tokens, tags, is_unk):
        if tag == "PUNC":
            bg, border, fg = "#f1f5f9", "#cbd5e1", "#334155"
        elif unk:
            bg, border, fg = "#fef3c7", "#f59e0b", "#92400e"
        else:
            bg, border, fg = "#e0f2fe", "#38bdf8", "#075985"
        suffix = " · UNK" if unk else ""
        chips.append(
            f"<span class='tag-chip' style='background:{bg};border:1px solid {border};color:{fg};'>"
            f"<b>{html.escape(tok)}</b>"
            f"<span class='tag-code' style='color:{fg};'>{html.escape(tag)}{suffix}</span>"
            f"</span>"
        )
    st.markdown("<div class='tag-row'>" + "".join(chips) + "</div>", unsafe_allow_html=True)


def main() -> None:
    model = get_model()
    prep_summary = load_json("outputs/preprocessing_summary.json")
    wic_eval = load_json("outputs/wic_evaluation_summary.json")
    gpac_app = load_json("outputs/gpac_application_summary.json")
    gpac_eval = load_json("outputs/gpac_manual_eval_results.json")["summary"]
    viterbi_demo = load_json("outputs/viterbi_demo.json")

    st.title("Amharic POS Tagger")
    st.caption("First-order HMM with log-space Viterbi decoding · Trained on WIC · Evaluated on WIC & GPAC")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "WIC Corpus",
        f"{prep_summary['total_tokens']:,}",
        f"{prep_summary['total_sentences']:,} sents · 31 tags",
        delta_color="off",
    )
    c2.metric(
        "HMM Settings",
        f"α={model.alpha} · k={model.unk_threshold_k}",
        f"{model.unk_idx:,} words · {len(model.vocab) - model.unk_idx} UNK classes",
        delta_color="off",
    )
    c3.metric(
        "WIC Test Acc",
        f"{wic_eval['hmm']['overall_accuracy']:.2f}%",
        f"+{wic_eval['hmm']['unknown_accuracy'] - wic_eval['mft_baseline']['unknown_accuracy']:.1f}% UNK vs MFT",
    )
    c4.metric(
        "GPAC Manual Acc",
        f"{gpac_eval['accuracy_pct']:.2f}%",
        f"{gpac_app['sentences_extracted']} tagged · {gpac_app['unknown_rate_pct']:.1f}% OOV",
        delta_color="off",
    )

    tabs = st.tabs(
        [
            "Live Tagger",
            "Viterbi Trace",
            "WIC & Params",
            "Test Results",
            "GPAC & Errors",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Live Tagger
    # ------------------------------------------------------------------
    with tabs[0]:
        preset_options = ["Custom input..."] + DEFAULT_DEMO_SENTENCES
        preset_labels = {
            "Custom input...": "Custom input",
            **{s: f"Sample {i}" for i, s in enumerate(DEFAULT_DEMO_SENTENCES, start=1)},
        }
        col_in, col_preset = st.columns([3, 1])
        with col_preset:
            preset = st.selectbox(
                "Preset",
                preset_options,
                index=1,
                format_func=lambda x: preset_labels[x],
            )
        default_text = DEFAULT_DEMO_SENTENCES[0] if preset == "Custom input..." else preset
        with col_in:
            sentence_input = st.text_input("Amharic sentence", value=default_text)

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

            st.markdown(
                "<div class='legend-line'>🔵 Known &nbsp;&nbsp; 🟠 Unknown (&lt;UNK&gt; class) &nbsp;&nbsp; ⚪ Punctuation</div>",
                unsafe_allow_html=True,
            )
            render_tag_badges(tokens, pred_tags, is_unk)
            st.caption(
                f"{len(tokens)} tokens · {sum(is_unk)} unknown · log P(W, T̂) = {log_prob:.4f}"
            )

            rows = []
            for tok, m_tok, tag, unk in zip(tokens, mapped_tokens, pred_tags, is_unk):
                ti = model.tag_to_idx[tag]
                wi = model.word_to_idx.get(m_tok, model.unk_idx)
                rows.append(
                    {
                        "Word": tok,
                        "Tag": tag,
                        "Vocab": m_tok if unk else "KNOWN",
                        "B(w | tag)": f"{model.B[ti, wi]:.3e}",
                    }
                )
            with st.expander("Token breakdown", expanded=True):
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.info("Type or select an Amharic sentence above.")

    # ------------------------------------------------------------------
    # TAB 2: Viterbi Trace & Underflow
    # ------------------------------------------------------------------
    with tabs[1]:
        uf = viterbi_demo["underflow_demo"]
        ucol1, ucol2 = st.columns(2)
        ucol1.metric(
            f"Raw float64 product ({uf['sentence_length']} tokens)",
            f"{uf['raw_float64_product']}",
            "Underflows below 1e-308",
            delta_color="off",
        )
        ucol2.metric(
            f"Log-space Viterbi ({uf['sentence_length']} tokens)",
            f"{uf['log_space_score']:.2f}",
            f"56-tok test: {uf['longest_test_raw_float64_product']:.2e} vs {uf['longest_test_log_space_score']:.2f}",
            delta_color="off",
        )

        st.divider()
        trace_input = st.text_input(
            "Sentence to trace (1–10 tokens)",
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

            st.markdown(
                "**Result:** "
                + " → ".join(f"`{w}/{t}`" for w, t in zip(trace.words, trace.predicted_tags))
                + f" &nbsp;|&nbsp; `log P = {trace.best_log_prob:.4f}`"
            )

            v_df = pd.DataFrame(
                {
                    f"i={p + 1} ({w})": [round(float(trace.V[p, idx]), 4) for idx in focus_indices]
                    for p, w in enumerate(trace.mapped_words)
                },
                index=focus_tags,
            )
            bp_df = pd.DataFrame(
                {
                    f"bp_{p + 1} ({trace.mapped_words[p]})": [
                        model.tags[int(trace.bp[p, idx])] for idx in focus_indices
                    ]
                    for p in range(1, len(trace_tokens))
                },
                index=focus_tags,
            )

            vc1, vc2 = st.columns(2)
            with vc1:
                st.caption("Viterbi log scores V_i(t) — O(n·|T|²) time, O(n·|T|) space")
                st.dataframe(v_df, width="stretch")
            with vc2:
                st.caption("Backpointers bp_i(t)")
                if not bp_df.empty:
                    st.dataframe(bp_df, width="stretch")

            bt_steps = [f"t_{len(trace_tokens)}* = {trace.predicted_tags[-1]}"]
            for i in range(len(trace_tokens) - 1, 0, -1):
                bt_steps.append(f"t_{i}* = bp_{i + 1}({trace.predicted_tags[i]}) = {trace.predicted_tags[i - 1]}")
            st.caption("Backtrack: " + "  →  ".join(bt_steps))
        else:
            st.warning("Enter 1 to 10 tokens to view the matrix trace.")

    # ------------------------------------------------------------------
    # TAB 3: WIC & Params
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Article Split (80/10/10, seed 42)")
        st.dataframe(load_csv("outputs/subset_summary.csv"), width="stretch", hide_index=True)

        st.subheader("Validation Grid Search")
        tuning_df = load_csv("outputs/validation_tuning.csv")
        st.dataframe(tuning_df, width="stretch", hide_index=True)
        chart_df = tuning_df.pivot(index="alpha", columns="unk_k", values="val_accuracy_pct")
        chart_df.columns = [f"k={c}" for c in chart_df.columns]
        st.line_chart(chart_df)

        st.subheader("Preprocessing Log")
        st.dataframe(load_csv("outputs/preprocessing_decisions.csv"), width="stretch", hide_index=True)

        st.divider()
        pc1, pc2 = st.columns([1, 1.3])
        with pc1:
            st.subheader("Initial π(t)")
            st.dataframe(load_csv("outputs/pi_table.csv").head(12), width="stretch", hide_index=True)
            st.subheader("Top Emissions B(t, w)")
            st.dataframe(load_csv("outputs/emission_top_words.csv").head(12), width="stretch", hide_index=True)
        with pc2:
            st.subheader("Transition Matrix A")
            st.image(str(OUTPUTS_DIR / "transition_heatmap.png"), width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: Test Results
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("WIC Test Set vs. MFT Baseline")
        st.dataframe(load_csv("outputs/baseline_comparison.csv"), width="stretch", hide_index=True)

        ec1, ec2 = st.columns([1, 1.2])
        with ec1:
            st.subheader("Top 5 Confusions")
            st.dataframe(load_csv("outputs/wic_top5_confusions.csv"), width="stretch", hide_index=True)
            st.subheader("Per-Tag Metrics (31 Tags)")
            st.dataframe(load_csv("outputs/wic_per_tag_metrics.csv"), width="stretch", hide_index=True)
        with ec2:
            st.subheader("Confusion Matrix (Row-Normalised)")
            st.image(str(OUTPUTS_DIR / "wic_confusion_matrix.png"), width="stretch")

    # ------------------------------------------------------------------
    # TAB 5: GPAC & Errors
    # ------------------------------------------------------------------
    with tabs[4]:
        gc1, gc2 = st.columns(2)
        with gc1:
            st.subheader("GPAC Auto-Tagging (600 Sentences)")
            st.caption(
                f"{gpac_app['total_tokens']:,} tokens · {gpac_app['unknown_tokens']:,} unknown ({gpac_app['unknown_rate_pct']:.2f}% OOV)"
            )
            dom_df = pd.DataFrame(
                [{"Domain": k, **v} for k, v in gpac_app["domain_oov_breakdown"].items()]
            )
            st.dataframe(dom_df, width="stretch", hide_index=True)
        with gc2:
            st.subheader("Manual Evaluation (25 Sentences)")
            st.caption(
                f"{gpac_eval['manual_tokens']} tokens · Acc {gpac_eval['accuracy_pct']:.2f}% "
                f"(Known {gpac_eval['known_accuracy_pct']:.2f}% · UNK {gpac_eval['unknown_accuracy_pct']:.2f}%) · "
                f"Macro F1 {gpac_eval['macro_f1_observed_tags_pct']:.2f}%"
            )
            auto_preview = load_csv("outputs/gpac_auto_tagged.tsv", sep="\t").head(30)
            st.dataframe(auto_preview, width="stretch", hide_index=True, height=215)

        st.divider()
        st.subheader("Error Analysis")
        err_data = load_json("outputs/error_analysis_examples.json")
        cause_map = {
            "1_ambiguous_known_words": "1. Ambiguous known words",
            "2_unknown_morphological_words": "2. Unknown morphological words",
            "3_domain_shift_gpac": "3. Domain shift (WIC → GPAC)",
            "4_rare_tags": "4. Rare tags",
            "5_first_order_context_limit": "5. First-order Markov limit",
            "6_tokenisation_preprocessing_effects": "6. Tokenisation & preprocessing",
        }
        chosen_key = st.selectbox(
            "Error category",
            list(cause_map.keys()),
            format_func=lambda k: cause_map[k],
        )
        st.dataframe(pd.DataFrame(err_data[chosen_key]), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
