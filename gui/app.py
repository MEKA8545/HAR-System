"""HAR Intelligence — interactive human activity recognition research dashboard.

Run from the repository root:
    python -m streamlit run gui/app.py

All ranking and demo results use VALIDATION windows. The official test set is
intentionally excluded from the dashboard until the final evaluation protocol.
"""
from __future__ import annotations

import html
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from gui.visuals import (
    CHANNELS, LABELS, MODEL_META, MODEL_ORDER, class_f1_table,
    comparison_figure, confusion_figure, distribution_figure, history_figure,
    model_config, model_history, parameter_count, read_json, sensor_figure,
    top_confusions, validation_metrics,
)
from training.data import CONFIG, load_split
from training.inference import available_models, predict, validate_windows

st.set_page_config(
    page_title="HAR Intelligence | Human Activity Recognition",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown("<style>" + (ROOT / "gui/theme.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)

READY = available_models()
METRICS = validation_metrics()
SAMPLE_COUNT = 10_299  # UCI HAR documented full dataset count (train + official test).
ACTIVITY_ICONS = ["🚶", "🪜", "↘", "🪑", "🧍", "🛌"]


@st.cache_data(show_spinner=False)
def validation_data():
    return load_split("val")


@st.cache_data(show_spinner=False)
def training_data():
    return load_split("train")


def safe(text) -> str:
    return html.escape(str(text), quote=True)


def heading(title: str, subtitle: str | None = None):
    st.markdown(f'<div class="har-section"><span class="accent">✦</span>{safe(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="har-soft">{safe(subtitle)}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, note: str, tone: str = ""):
    st.markdown(
        f'<div class="har-kpi {safe(tone)}">'
        f'<div class="har-kpi-label">{safe(label)}</div>'
        f'<div class="har-kpi-value">{safe(value)}</div>'
        f'<div class="har-kpi-note">{safe(note)}</div></div>',
        unsafe_allow_html=True,
    )


def badge(text: str, kind: str = "ok"):
    cls = "har-pill" if kind == "ok" else f"har-pill {kind}"
    return f'<span class="{cls}">{safe(text)}</span>'


def panel(title: str, content: str):
    st.markdown(
        f'<div class="har-panel"><div class="har-panel-title">{safe(title)}</div>'
        f'<div class="har-panel-sub">{content}</div></div>',
        unsafe_allow_html=True,
    )


def figure(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def metric_table(metrics: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for model_id in MODEL_ORDER:
        if model_id not in metrics:
            continue
        m = metrics[model_id]
        rows.append({
            "Model": MODEL_META[model_id]["name"],
            "Accuracy": round(100 * m["accuracy"], 2),
            "Macro F1": round(100 * m["f1_macro"], 2),
            "Macro Precision": round(100 * m["precision_macro"], 2),
            "Macro Recall": round(100 * m["recall_macro"], 2),
            "Parameters": parameter_count(model_id),
            "Split": "Validation",
        })
    return pd.DataFrame(rows)


def probability_bars(probabilities: np.ndarray):
    blocks = []
    for i, name in enumerate(LABELS):
        p = float(probabilities[i])
        width = max(0, min(100, p * 100))
        blocks.append(
            f'<div class="har-prob-row">'
            f'<div class="har-prob-label">{safe(name)}</div>'
            f'<div class="har-prob-bg"><div class="har-prob-fill" style="width:{width:.3f}%"></div></div>'
            f'<div class="har-prob-percent">{p:.1%}</div></div>'
        )
    st.markdown('<div class="har-panel"><div class="har-panel-title">Activity probabilities</div>' + "".join(blocks) + "</div>", unsafe_allow_html=True)


def model_status_cards():
    cols = st.columns(4)
    for col, model_id in zip(cols, MODEL_ORDER):
        meta = MODEL_META[model_id]
        ready = model_id in READY
        params = parameter_count(model_id)
        with col:
            panel(
                meta["name"],
                badge("● TRAINED", "ok") if ready else badge("○ WAITING FOR CHECKPOINT", "pending")
            )
            st.caption(f'{params:,} parameters' if params else meta["type"])


def prediction_result(model_id: str, batch: np.ndarray, actual: int | None = None):
    """Render a real inference result; never synthesize scores."""
    with st.spinner("Running the trained model…"):
        result = predict(model_id, batch)
    label = result["labels"][0]
    confidence = float(result["confidence"][0])
    correct = actual is not None and int(result["class_ids"][0]) == int(actual)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(
            f'<div class="har-prediction">'
            f'<div class="har-pred-label">PREDICTED HUMAN ACTIVITY</div>'
            f'<div class="har-pred-activity">{safe(label)}</div>'
            f'<div class="har-pred-label">Selected: {safe(MODEL_META[model_id]["name"])}</div>'
            f'<div class="har-divider"></div>'
            f'<div class="har-pred-label">MODEL CONFIDENCE</div>'
            f'<div class="har-pred-confidence">{confidence:.1%}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if actual is not None:
            st.markdown(
                f'<p style="margin-top:.8rem">Ground truth: <b>{safe(LABELS[int(actual)])}</b> &nbsp;'
                + (badge("✓ Correct") if correct else badge("✕ Different prediction", "warn"))
                + "</p>",
                unsafe_allow_html=True,
            )
        else:
            st.caption("Ground truth unavailable for uploaded data. This is a prediction only.")
    with c2:
        probability_bars(result["probabilities"][0])
    return result


def comparison_on_window(batch: np.ndarray, actual: int | None):
    if not READY:
        st.warning("No saved models were found.")
        return
    results = []
    for model_id in MODEL_ORDER:
        if model_id not in READY:
            continue
        output = predict(model_id, batch)
        predicted = int(output["class_ids"][0])
        row = {
            "Model": MODEL_META[model_id]["name"],
            "Predicted": LABELS[predicted],
            "Confidence": f'{float(output["confidence"][0]):.1%}',
        }
        if actual is not None:
            row["Match"] = "✓ Correct" if predicted == int(actual) else "✕ Incorrect"
        results.append(row)
    st.dataframe(pd.DataFrame(results), hide_index=True, use_container_width=True)
    if actual is not None:
        st.caption(f"All available saved models evaluated the same validation window. Ground truth: {LABELS[int(actual)]}.")
    else:
        st.caption("All available models received the same uploaded window. No reference label was supplied.")


def sidebar():
    st.sidebar.markdown(
        '<div class="har-brand"><div class="har-brand-badge">⚡</div>'
        '<div><div class="har-brand-title">HAR <span>Intelligence</span></div>'
        '<div class="har-brand-sub">DEEP LEARNING RESEARCH SYSTEM</div></div></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="har-nav-label">Workspace</div>', unsafe_allow_html=True)
    pages = [
        "◈  Overview",
        "✦  Activity Prediction",
        "▥  Model Comparison",
        "◉  Dataset Explorer",
        "⬡  Project & Methods",
    ]
    selection = st.sidebar.radio("Navigation", pages, label_visibility="collapsed")
    st.sidebar.markdown(
        '<div class="har-status">'
        f'<span class="har-dot"></span><b>{len(READY)} / 4 checkpoints available</b>'
        '<div style="font-size:.75rem;color:#a4bad6;margin-top:.45rem">'
        'Validation-only research workspace · No test-set inference</div></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        '<p style="color:#6f88a9;font-size:.7rem;line-height:1.6;margin-top:1rem">'
        'UCI HAR · 50 Hz · 128 steps · 9 channels<br>'
        'Designed for offline demonstrations</p>',
        unsafe_allow_html=True,
    )
    return selection


def overview():
    st.markdown(
        '<section class="har-hero">'
        '<div class="har-eyebrow">AI × Human Motion × Deep Learning</div>'
        '<h1>Decoding human motion<br><em>one signal at a time.</em></h1>'
        '<p>An interactive research experience for recognizing six daily activities '
        'using smartphone inertial signals, four deep learning architectures, '
        'and a subject-safe evaluation protocol.</p>'
        '<div class="har-tag-row">'
        '<span class="har-tag">⚡ 50 Hz inertial data</span>'
        '<span class="har-tag">◈ 128 × 9 input</span>'
        '<span class="har-tag">✧ Validation-first experiments</span>'
        '</div></section>',
        unsafe_allow_html=True,
    )
    st.write("")
    best = max(METRICS, key=lambda k: METRICS[k]["f1_macro"]) if METRICS else None
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("ARCHITECTURES", "04", f"{len(READY)} checkpoints ready", "blue")
    with k2:
        kpi("ACTIVITY CLASSES", "06", "Daily movement categories", "purple")
    with k3:
        kpi("RECORDED WINDOWS", f"{SAMPLE_COUNT:,}", "UCI HAR documented full dataset")
    with k4:
        kpi("TOP VALIDATION F1", f'{METRICS[best]["f1_macro"]:.2%}' if best else "—",
            MODEL_META[best]["short"] if best else "Awaiting validation metrics", "gold")
    heading("Research performance", "Actual local validation metrics; the official held-out test set is not included.")
    left, right = st.columns([1.4, 1])
    with left:
        if METRICS:
            figure(comparison_figure(METRICS))
        else:
            panel("Awaiting local results", "Run the model training scripts on the shared preprocessed data to generate validation metrics.")
    with right:
        if METRICS:
            leaderboard = sorted(METRICS, key=lambda k: METRICS[k]["f1_macro"], reverse=True)
            rows = []
            for rank, key in enumerate(leaderboard, start=1):
                m = METRICS[key]
                rows.append(f'<div class="har-step"><span class="har-step-num">0{rank}</span>'
                            f'<div><div class="har-step-title">{safe(MODEL_META[key]["name"])}</div>'
                            f'<div class="har-step-desc">Macro F1 {m["f1_macro"]:.2%} · Accuracy {m["accuracy"]:.2%}</div>'
                            '</div></div>')
            panel("Validation leaderboard", "".join(rows))
        else:
            panel("Leaderboard", "No validation JSON files available yet.")
    heading("The recognition pipeline")
    steps = [
        ("01", "Sensor acquisition", "Previously recorded UCI HAR smartphone accelerometer and gyroscope signals."),
        ("02", "Preprocessing", "Train-fitted per-channel normalization and disjoint-subject train/validation split."),
        ("03", "Deep learning inference", "CNN, LSTM, hybrid CNN-LSTM, and improved CNN-BiLSTM architectures."),
        ("04", "Interpretable prediction", "Six activity probabilities, predicted label and model comparison."),
    ]
    columns = st.columns(4)
    for column, (num, title, desc) in zip(columns, steps):
        with column:
            st.markdown(
                f'<div class="har-panel"><div class="har-step-num">{num}</div>'
                f'<div class="har-panel-title">{safe(title)}</div>'
                f'<div class="har-panel-sub">{safe(desc)}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown(
        '<div class="har-ribbon">🔬 <b>Research integrity:</b> Validation scores help select models. '
        'Final test performance is evaluated separately only after configurations are frozen. '
        'Predicted confidence is not the same as dataset accuracy.</div>',
        unsafe_allow_html=True,
    )


def validation_prediction():
    try:
        X_val, y_val = validation_data()
    except (OSError, ValueError) as exc:
        st.error(f"Validation files unavailable: {exc}. Run preprocessing first.")
        return

    left, right = st.columns([1, 1])
    with left:
        model_id = st.selectbox(
            "Selected architecture", list(READY),
            format_func=lambda k: MODEL_META[k]["name"], key="pred_model",
        )
    with right:
        activity = st.selectbox("Filter by actual activity", ["All activities"] + LABELS, key="pred_activity")
    if activity == "All activities":
        eligible = np.arange(len(y_val))
        filter_id = "all"
    else:
        eligible = np.flatnonzero(y_val == LABELS.index(activity))
        filter_id = str(LABELS.index(activity))
    if len(eligible) == 0:
        st.warning("No windows found for this activity.")
        return

    sample_key = f"demo_sample_{filter_id}"
    b1, b2, b3 = st.columns([1, 1.35, 2])
    with b1:
        if st.button("🎲 Random window", use_container_width=True):
            st.session_state[sample_key] = int(np.random.randint(1, len(eligible) + 1))
    with b2:
        if st.button("⚡ Find model disagreement", use_container_width=True, disabled=len(READY)<2):
            with st.spinner("Scanning validation windows for differing predictions…"):
                ids = [k for k in MODEL_ORDER if k in READY]
                candidates = X_val[eligible]
                preds = np.column_stack([predict(k, candidates)["class_ids"] for k in ids])
                differences = np.flatnonzero(np.any(preds != preds[:, [0]], axis=1))
            if len(differences):
                st.session_state[sample_key] = int(differences[0]) + 1
                st.session_state["demo_note"] = "Showing a real validation window on which at least two models disagree."
            else:
                st.session_state["demo_note"] = "No disagreements found within this filtered validation subset."
    with b3:
        position = st.slider("Validation window index within filter", 1, len(eligible), key=sample_key, value=1)
    if "demo_note" in st.session_state:
        st.caption(st.session_state["demo_note"])

    selected_idx = int(eligible[position - 1])
    window = X_val[selected_idx]
    actual = int(y_val[selected_idx])
    st.markdown(
        f'<div class="har-ribbon">◉ VALIDATION WINDOW <b>#{selected_idx+1}</b> &nbsp;·&nbsp; '
        f'Ground truth: <b>{safe(LABELS[actual])}</b> &nbsp;·&nbsp; '
        f'128 time steps × 9 channels &nbsp;·&nbsp; 2.56 seconds</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    try:
        prediction_result(model_id, window, actual=actual)
    except Exception as exc:
        st.error(f"Model prediction failed: {exc}")
        return
    st.write("")
    if st.button("⚡ Compare all available models on this exact window", use_container_width=True):
        st.session_state["show_demo_comparison"] = not st.session_state.get("show_demo_comparison", False)
    if st.session_state.get("show_demo_comparison"):
        heading("Side-by-side inference", "All models see identical preprocessed input data.")
        try:
            comparison_on_window(window, actual)
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")
    heading("Sensor signal explorer", "Three axes, 128 samples and no second normalization.")
    group = st.radio("Sensor group", ["Body acceleration", "Body gyroscope", "Total acceleration"], horizontal=True)
    figure(sensor_figure(window, group))
    st.caption("The displayed signals are standardized using the statistics fitted on the training subjects only.")


def uploaded_prediction():
    st.markdown(
        '<div class="har-ribbon">📁 <b>Custom input:</b> upload only a compatible, '
        'already-preprocessed numeric .npy window shaped (128, 9) or (N, 128, 9), '
        'with the exact nine-channel order and training-fitted normalization. '
        'Unprocessed phone recordings are not compatible with this model contract.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    accepted = st.checkbox("I confirm the array uses the exact channel order and existing train-fitted normalization.")
    uploaded = st.file_uploader("Upload compatible .npy array", type=["npy"], accept_multiple_files=False)
    if not uploaded:
        return
    if not accepted:
        st.warning("Please confirm the preprocessing requirements before running inference.")
        return
    try:
        batch = validate_windows(np.load(io.BytesIO(uploaded.getvalue()), allow_pickle=False))
    except Exception as exc:
        st.error(f"Invalid input array: {exc}")
        return
    st.success(f"Validated {len(batch)} normalized window(s) with shape {tuple(batch.shape[1:])}.")
    chosen = st.number_input("Window number in uploaded array", min_value=1, max_value=int(len(batch)), value=1, step=1)
    model_id = st.selectbox("Architecture", list(READY), format_func=lambda k: MODEL_META[k]["name"], key="upload_model")
    window = batch[int(chosen)-1]
    try:
        prediction_result(model_id, window)
    except Exception as exc:
        st.error(f"Inference failed: {exc}")
        return
    if st.checkbox("Compare all available models on this uploaded window"):
        try:
            comparison_on_window(window, None)
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")
    heading("Uploaded sensor traces")
    group = st.radio("Sensor group", ["Body acceleration", "Body gyroscope", "Total acceleration"], horizontal=True, key="upload_group")
    figure(sensor_figure(window, group))


def predictions():
    st.markdown(
        '<div class="har-eyebrow">Interactive inference lab</div>'
        '<h1>See movement. <span style="color:#1fe6d7">Predict activity.</span></h1>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="har-ribbon">This is <b>offline inference</b> on prerecorded inertial windows, '
        'not webcam recognition or a live phone sensor feed. '
        'Confidence is a softmax probability, not proof of correctness.</div>',
        unsafe_allow_html=True,
    )
    if not READY:
        st.warning("No trained model checkpoint exists locally. Expected saved_models/{id}.keras.")
        return
    tabs = st.tabs(["✦ Real validation window", "⇧ Compatible .npy upload"])
    with tabs[0]:
        validation_prediction()
    with tabs[1]:
        uploaded_prediction()


def comparisons():
    st.markdown('<div class="har-eyebrow">Benchmark laboratory</div><h1>Model <span style="color:#b78bff">Comparison</span></h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="har-ribbon">Every displayed score below is from the subject-disjoint '
        '<b>validation split</b>. Old test results are intentionally ignored during tuning. '
        'The leaderboard will include CNN after its validation run produces metrics_val.json.</div>',
        unsafe_allow_html=True,
    )
    if not METRICS:
        st.warning("No validation metrics found. Train the models to create results/<id>/metrics_val.json.")
        return
    heading("Head-to-head performance", "Macro F1 is the experiment-selection metric.")
    a, b = st.columns([1.25, 1])
    with a:
        figure(comparison_figure(METRICS))
    with b:
        table = metric_table(METRICS)
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button("↓ Download validation results (CSV)", data=table.to_csv(index=False),
                           file_name="har_validation_comparison.csv", mime="text/csv", use_container_width=True)
        best = max(METRICS, key=lambda k: METRICS[k]["f1_macro"])
        st.markdown(
            f'<div class="har-panel"><div class="har-panel-title">✦ Best validation macro F1</div>'
            f'<div class="har-pred-activity">{safe(MODEL_META[best]["short"])}</div>'
            f'<div class="har-pred-confidence">{METRICS[best]["f1_macro"]:.2%}</div>'
            f'<div class="har-panel-sub">Selection based on the validation set, not official test performance.</div></div>',
            unsafe_allow_html=True,
        )

    heading("Inside each architecture", "Inspect confusion patterns, per-class scores, and training dynamics.")
    selected = st.selectbox("Select model for detailed inspection", [k for k in MODEL_ORDER if k in METRICS],
                            format_func=lambda k: MODEL_META[k]["name"], key="comparison_select")
    metric = METRICS[selected]
    cfg = model_config(selected)
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.metric("Validation accuracy", f'{metric["accuracy"]:.2%}')
    with p2:
        st.metric("Macro F1", f'{metric["f1_macro"]:.2%}')
    with p3:
        st.metric("Parameters", f'{parameter_count(selected):,}' if parameter_count(selected) else "—")
    with p4:
        secs = cfg.get("train_time_sec", cfg.get("runtime_seconds"))
        st.metric("Training time", f"{float(secs):.1f}s" if secs is not None else "—")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("#### Confusion matrix · Validation")
        figure(confusion_figure(metric))
    with c2:
        st.markdown("#### Per-class metrics · Validation")
        frame = class_f1_table(metric)
        frame[["Precision", "Recall", "F1"]] = 100 * frame[["Precision", "Recall", "F1"]]
        st.dataframe(frame, hide_index=True, use_container_width=True)
        errors = top_confusions(metric, limit=4)
        if errors:
            heading("Most frequent confusions")
            for count, true, pred in errors:
                st.markdown(f'<div class="har-step"><div class="har-step-desc">'
                            f'<b style="color:#e5eeff">{safe(true)} → {safe(pred)}</b><br>'
                            f'{count} validation windows</div></div>', unsafe_allow_html=True)
        else:
            st.success("No misclassifications in this validation confusion matrix.")
    history = model_history(selected)
    if history is not None:
        heading("Learning curves", "Training and validation history from the saved experiment artifacts.")
        metric_name = st.radio("Learning curve", ["accuracy", "loss"], horizontal=True)
        figure(history_figure(history, metric_name))
    else:
        st.info("Training history not available for this model.")
    st.caption("Training setups may differ in regularization and architecture; validation results quantify current experiments, not causality.")


def dataset_explorer():
    st.markdown('<div class="har-eyebrow">Data intelligence</div><h1>Explore the <span style="color:#1de1d4">signals.</span></h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="har-ribbon">UCI HAR smartphones dataset · 30 participants · 50 Hz · '
        '50% overlapping windows · nine inertial channels. '
        'Training/validation subjects are disjoint; the official nine-subject test set stays held out.</div>',
        unsafe_allow_html=True,
    )
    c1,c2,c3,c4=st.columns(4)
    with c1: kpi("FULL DATASET", "10,299", "Documented UCI HAR windows")
    with c2: kpi("WINDOW LENGTH", "2.56 s", "128 samples at 50 Hz", "purple")
    with c3: kpi("SENSOR CHANNELS", "09", "Acceleration + gyroscope", "blue")
    with c4: kpi("ACTIVITY LABELS", "06", "Walking to laying", "gold")

    try:
        train_x, train_y = training_data()
        val_x, val_y = validation_data()
    except (OSError, ValueError) as exc:
        st.error(f"Processed training/validation data missing: {exc}. Run preprocessing locally.")
        return

    heading("Subject-safe data split", "The official test set is not loaded on this page.")
    a,b,c=st.columns(3)
    with a: st.metric("Training · 17 subjects", f"{len(train_y):,} windows")
    with b: st.metric("Validation · 4 subjects", f"{len(val_y):,} windows")
    with c: st.metric("Official test · 9 subjects", "2,947 windows")
    left,right=st.columns([1.1,1])
    with left:
        heading("Class distribution", "Training + validation windows only (not test).")
        combined = np.concatenate((train_y,val_y))
        figure(distribution_figure(combined))
    with right:
        heading("Preprocessing workflow")
        panel("01 / Subject grouping", "Training: 17 subjects · Validation: 4 different subjects. No subject appears in both splits.")
        panel("02 / Channel-wise normalization", "Per-channel mean and standard deviation fitted on training windows only; applied unchanged to validation.")
        panel("03 / Model-ready tensors", "Each 2.56-second window becomes float32 (128, 9). Labels are integers 0–5.")
    heading("Explore a real validation window")
    selected_activity = st.selectbox("Choose activity", LABELS, key="data_activity")
    eligible = np.flatnonzero(val_y == LABELS.index(selected_activity))
    if not len(eligible):
        st.warning("No samples for this class.")
        return
    sample_num = st.slider("Example window", 1, len(eligible), key=f"data_index_{LABELS.index(selected_activity)}")
    window = val_x[int(eligible[sample_num-1])]
    group = st.radio("Channels to visualize", ["Body acceleration", "Body gyroscope", "Total acceleration"], horizontal=True, key="data_group")
    figure(sensor_figure(window, group))

    normal_file = ROOT / "data/processed/normalization.npz"
    if normal_file.exists():
        try:
            with np.load(normal_file, allow_pickle=False) as stats:
                mean = np.asarray(stats["mean"]).reshape(-1)
                std = np.asarray(stats["std"]).reshape(-1)
            if len(mean) == 9 and len(std) == 9:
                with st.expander("🔬 Training-fitted normalization statistics"):
                    df = pd.DataFrame({"Sensor channel": CHANNELS, "Training mean": mean, "Training std": std})
                    st.dataframe(df, hide_index=True, use_container_width=True)
        except (OSError, KeyError, ValueError) as exc:
            st.caption(f"Normalization statistics could not be read: {exc}")

    heading("Exploratory data analysis")
    eda_paths = [
        ("Walking · sample sensor trace", ROOT/"results/eda/walking.png"),
        ("Standing · sample sensor trace", ROOT/"results/eda/standing.png"),
        ("Body acceleration RMS · original EDA", ROOT/"results/eda/activity_rms_boxplot.png"),
    ]
    visible = [(label,path) for label,path in eda_paths if path.is_file()]
    if visible:
        cols = st.columns(min(2,len(visible)))
        for i,(label,path) in enumerate(visible):
            with cols[i%len(cols)]:
                st.image(str(path), caption=label, use_container_width=True)
    else:
        st.caption("Optional EDA figures are not available in results/eda/.")
    st.markdown(
        '<div class="har-ribbon">The body-acceleration RMS is an <b>EDA descriptor only</b>; '
        'the four neural networks receive all nine normalized time-series channels, '
        'not this scalar feature.</div>',
        unsafe_allow_html=True,
    )


def project_methods():
    st.markdown('<div class="har-eyebrow">Under the hood</div><h1>Built with <span style="color:#1ee8d7">scientific discipline.</span></h1>', unsafe_allow_html=True)
    heading("The activity recognition task")
    panel(
        "Six activities · Nine inertial channels",
        "Identify Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing or Laying "
        "from 2.56-second smartphone inertial windows (128 time steps × 9 channels). "
        "A single window is classified into six softmax probabilities."
    )
    heading("Architectures and roles")
    for model_id in MODEL_ORDER:
        meta = MODEL_META[model_id]
        availability = badge("Trained checkpoint available") if model_id in READY else badge("Pending saved checkpoint", "pending")
        panel(meta["name"], f'{availability}<div style="margin-top:.6rem">{safe(meta["summary"])}</div>')
    heading("Evaluation protocol")
    for num,title,desc in [
        ("01","Disjoint subjects","Train on 17 subjects, validate on 4 distinct subjects, hold out 9 official test subjects."),
        ("02","Leakage-safe normalization","Fit mean and standard deviation only on training windows, re-use them for all splits."),
        ("03","Controlled model selection","Seed 42, Adam, early stopping; choose configurations using validation macro F1."),
        ("04","Frozen-model test","Use the official test split only at the end, after architectures and settings are fixed."),
    ]:
        st.markdown(
            f'<div class="har-step"><div class="har-step-num">{num}</div><div>'
            f'<div class="har-step-title">{safe(title)}</div>'
            f'<div class="har-step-desc">{safe(desc)}</div></div></div>',
            unsafe_allow_html=True,
        )
    heading("What the demo can and cannot do")
    l,r=st.columns(2)
    with l:
        panel("✓ Supported", "Load saved Keras models, classify real normalized validation windows, "
              "compare models on identical input, inspect probabilities, plot signals, "
              "and accept correctly preprocessed .npy windows.")
    with r:
        panel("✕ Not claimed", "Real-time phone sensing, video-based pose recognition, automatic "
              "normalization of unknown sensor formats, guaranteed calibrated confidence, "
              "or final test performance before the team freezes its configurations.")
    st.markdown(
        '<p class="har-soft">Dataset reference: '
        '<a href="https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones" target="_blank">'
        'UCI Human Activity Recognition Using Smartphones</a>.</p>',
        unsafe_allow_html=True,
    )


page = sidebar()
if page.endswith("Overview"):
    overview()
elif "Prediction" in page:
    predictions()
elif "Comparison" in page:
    comparisons()
elif "Dataset" in page:
    dataset_explorer()
else:
    project_methods()

st.markdown(
    '<div class="har-footer">HAR INTELLIGENCE &nbsp;·&nbsp; HUMAN ACTIVITY RECOGNITION '
    '&nbsp;·&nbsp; UCI HAR RESEARCH DEMONSTRATION &nbsp;·&nbsp; VALIDATION-ONLY WORKSPACE</div>',
    unsafe_allow_html=True,
)
