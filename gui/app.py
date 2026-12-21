"""HAR demonstration dashboard. Run from repo root:
python -m streamlit run gui/app.py
"""
from pathlib import Path
import sys

# Streamlit executes this file as a script, not as a package module.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from training.data import CONFIG, load_split
from training.inference import available_models, predict

st.set_page_config(page_title="HAR Activity Recognition", page_icon="🏃", layout="wide")
st.title("Human Activity Recognition")
st.caption("CNN • LSTM • CNN-LSTM • Improved CNN-BiLSTM | UCI HAR inertial windows")
st.info("Demo uses **preprocessed validation windows**, not live sensor readings or the held-out final test set. Confidence is a model probability, not guaranteed correctness.")

paths = available_models()
if not paths:
    st.error("No trained models found under saved_models/. Train a model first.")
    st.stop()

names = {"cnn": "CNN Baseline", "lstm": "LSTM Baseline", "cnn_lstm": "CNN-LSTM Hybrid", "improved": "Improved CNN-BiLSTM"}
model_id = st.selectbox("Choose a trained model", list(paths), format_func=lambda m: names.get(m, m))

try:
    X_val, y_val = load_split("val")
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Validation data unavailable: {exc}. Run preprocessing locally first.")
    st.stop()

labels = CONFIG["labels"]
class_name = st.selectbox("Activity to inspect", labels)
label_id = labels.index(class_name)
eligible = np.flatnonzero(y_val == label_id)
if not len(eligible):
    st.warning("No validation windows for this activity.")
    st.stop()

choice = st.slider("Window within selected activity", 1, int(len(eligible)), 1)
index = int(eligible[choice - 1])
window = X_val[index]

try:
    result = predict(model_id, window)
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    st.stop()

pred_id = int(result["class_ids"][0])
pred_name = result["labels"][0]
conf = float(result["confidence"][0])
p = result["probabilities"][0]

a,b,c = st.columns(3)
a.metric("Predicted activity", pred_name)
b.metric("Model confidence", f"{conf:.1%}")
c.metric("Ground truth", labels[int(y_val[index])])
if pred_id == int(y_val[index]):
    st.success("Prediction matches the ground-truth label for this window.")
else:
    st.warning("Prediction differs from this window's ground-truth label.")

st.subheader("Class probabilities")
df = pd.DataFrame({"Activity": labels, "Probability": p})
st.bar_chart(df.set_index("Activity"))

st.subheader("Normalized sensor signals (128 time steps)")
channel_names = CONFIG["channels"]
channel_group = st.radio("Channels", ["Body acceleration", "Body gyroscope", "Total acceleration"], horizontal=True)
slices = {"Body acceleration": slice(3,6), "Body gyroscope": slice(6,9), "Total acceleration": slice(0,3)}
selected = slices[channel_group]
fig, ax = plt.subplots(figsize=(10,3))
for j in range(selected.start,selected.stop):
    ax.plot(window[:,j],label=channel_names[j],linewidth=1.2)
ax.set_xlabel("Time step (50 Hz)")
ax.set_ylabel("Normalized sensor value (Z-score)")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
st.pyplot(fig)
plt.close(fig)

st.caption(f"Validation sample index: {index}. Input is already normalized using the training statistics; it is NOT normalized twice.")
st.divider()
st.subheader("Model availability")
for key in ("cnn","lstm","cnn_lstm","improved"):
    st.write(f"{'✅' if key in paths else '⏳'} {names[key]}")
st.caption("This application displays actual model predictions only. Final cross-model test metrics should be compared after the configurations are frozen.")
