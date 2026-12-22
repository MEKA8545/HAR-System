"""HAR Studio — clean Tkinter desktop UI for Human Activity Recognition.

Run from repository root:
    python -m gui.app

The application uses only locally saved Keras models and preprocessed validation
windows. It NEVER loads the official test split or trains a model.
"""
from __future__ import annotations

import queue
import random
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from gui.core import (
    DOCUMENTED_TEST_COUNT, DOCUMENTED_TOTAL, LABELS, MODEL_META, MODEL_ORDER,
    dataset, format_pct, model_history, model_parameters, validation_metrics,
)
from gui.desktop_charts import (
    confusion, distribution, learning_curves, model_comparison, probabilities, signals,
)
from training.inference import available_models, predict

BG = "#f4f7fa"
WHITE = "#ffffff"
NAVY = "#172d3d"
TEXT = "#1f3243"
SUB = "#4d6172"
BORDER = "#d7e2e9"
TEAL = "#078f83"
TEAL_PALE = "#e3f5f1"
BLUE_PALE = "#e9f2fa"
FONT = "Segoe UI"


class HARStudio(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("HAR Studio  |  Human Activity Recognition")
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        width = min(1260, max(980, screen_w - 90))
        height = min(770, max(630, screen_h - 105))
        self.geometry(f"{width}x{height}")
        self.minsize(980, 630)
        self.configure(bg=BG)

        self.available = available_models()
        self.metrics = validation_metrics()
        self.page = ""
        self.page_buttons = {}
        self.tasks = queue.Queue()
        self.processing = False
        self.validation = None

        self._setup_style()
        self._build_shell()
        self.show_page("Overview")

    def _setup_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Clean.TCombobox", padding=7, fieldbackground=WHITE,
                        background=WHITE, foreground=TEXT, arrowcolor=TEAL)
        style.map("Clean.TCombobox", fieldbackground=[("readonly", WHITE)],
                  foreground=[("readonly", TEXT)])
        style.configure("Clean.Treeview", font=(FONT, 10), rowheight=35,
                        background=WHITE, fieldbackground=WHITE, foreground=TEXT,
                        bordercolor=BORDER, borderwidth=0)
        style.configure("Clean.Treeview.Heading", font=(FONT, 10, "bold"),
                        background="#f0f5f8", foreground=NAVY, padding=8)
        style.map("Clean.Treeview", background=[("selected", TEAL_PALE)],
                  foreground=[("selected", NAVY)])
        style.configure("Vertical.TScrollbar", background="#c8d4dd", troughcolor=BG, borderwidth=0)

    def _label(self, parent, text, size=10, color=TEXT, weight="normal", bg=None, **kw):
        return tk.Label(parent, text=text, font=(FONT, size, weight), fg=color,
                        bg=bg or parent.cget("bg"), **kw)

    def _button(self, parent, text, command, primary=False, **kw):
        back = TEAL if primary else "#edf4f5"
        fore = WHITE if primary else NAVY
        button = tk.Button(parent, text=text, command=command,
                           bg=back, fg=fore, activebackground="#08796f" if primary else "#dce9ed",
                           activeforeground=WHITE if primary else NAVY,
                           relief="flat", bd=0, cursor="hand2",
                           font=(FONT, 10, "bold"), padx=16, pady=10, **kw)
        return button

    def _card(self, parent, padding=16):
        frame = tk.Frame(parent, bg=WHITE, highlightbackground=BORDER,
                         highlightthickness=1, bd=0, padx=padding, pady=padding)
        return frame

    def _card_title(self, parent, title, note=""):
        self._label(parent, title, size=12, color=NAVY, weight="bold").pack(anchor="w")
        if note:
            self._label(parent, note, size=10, color=SUB, wraplength=730,
                        justify="left").pack(anchor="w", pady=(4, 10))

    def _build_shell(self):
        sidebar = tk.Frame(self, bg=NAVY, width=223)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Label(sidebar, text="◉", font=(FONT, 24, "bold"),
                 fg="#5be2c7", bg=NAVY).pack(anchor="w", padx=27, pady=(27, 0))
        self._label(sidebar, "HAR Studio", size=18, weight="bold", color=WHITE, bg=NAVY).pack(
            anchor="w", padx=27, pady=(0, 4))
        self._label(sidebar, "ACTIVITY RECOGNITION", size=9, color="#c0d5df",
                    bg=NAVY).pack(anchor="w", padx=27, pady=(0, 36))
        self._label(sidebar, "WORKSPACE", size=9, weight="bold", color="#adc3d0",
                    bg=NAVY).pack(anchor="w", padx=27, pady=(0, 13))
        for page, symbol in [
            ("Overview", "▦"), ("Predict Activity", "◎"),
            ("Model Comparison", "◫"), ("Dataset Explorer", "▤"),
            ("About the Project", "ⓘ"),
        ]:
            btn = tk.Button(sidebar, text=f"  {symbol}   {page}",
                            font=(FONT, 10, "bold"), anchor="w",
                            bg=NAVY, fg="#e1edf1", relief="flat", bd=0,
                            activebackground="#284a58", activeforeground=WHITE,
                            cursor="hand2", padx=18, pady=13,
                            command=lambda name=page: self.show_page(name))
            btn.pack(fill="x", padx=11, pady=2)
            self.page_buttons[page] = btn

        tk.Frame(sidebar, bg="#2a4655", height=1).pack(fill="x", padx=22, pady=(35, 16))
        self.nav_status = self._label(
            sidebar, f"●  {len(self.available)} / 4 trained models",
            size=9, weight="bold", color="#70ddc9", bg=NAVY)
        self.nav_status.pack(anchor="w", padx=27)
        self._label(sidebar, "Offline · Validation only", size=8, color="#91aabd",
                    bg=NAVY).pack(anchor="w", padx=27, pady=(8, 0))

        main = tk.Frame(self, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        top = tk.Frame(main, bg=BG, padx=32, pady=19)
        top.pack(fill="x")
        self.page_title = self._label(top, "Overview", size=20, weight="bold", color=NAVY)
        self.page_title.pack(side="left")
        tk.Frame(main, bg=BORDER, height=1).pack(fill="x")

        self.scroll = tk.Canvas(main, bg=BG, highlightthickness=0, borderwidth=0)
        scroll_bar = ttk.Scrollbar(main, orient="vertical", command=self.scroll.yview)
        self.scroll.configure(yscrollcommand=scroll_bar.set)
        scroll_bar.pack(side="right", fill="y")
        self.scroll.pack(side="left", fill="both", expand=True)
        self.body = tk.Frame(self.scroll, bg=BG)
        self.body_id = self.scroll.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda _e: self.scroll.configure(scrollregion=self.scroll.bbox("all")))
        self.scroll.bind("<Configure>", lambda e: self.scroll.itemconfigure(self.body_id, width=e.width))
        self.body.bind("<Enter>", lambda _e: self.bind_all("<MouseWheel>", self._mousewheel))
        self.body.bind("<Leave>", lambda _e: self.unbind_all("<MouseWheel>"))

    def _mousewheel(self, event):
        self.scroll.yview_scroll(-int(event.delta / 120), "units")

    def _section(self, parent, title, note=""):
        block = tk.Frame(parent, bg=BG)
        block.pack(fill="x", pady=(20, 10))
        self._label(block, title, 14, NAVY, "bold").pack(anchor="w")
        if note:
            self._label(block, note, 10, SUB).pack(anchor="w", pady=(4, 0))
        return block

    def _intro(self, title, desc):
        self._label(self.body, title, 22, NAVY, "bold").pack(anchor="w", pady=(2, 5))
        self._label(self.body, desc, 11, SUB, wraplength=900,
                    justify="left").pack(anchor="w", pady=(0, 15))

    def _space(self, parent, height=12):
        tk.Frame(parent, bg=parent.cget("bg"), height=height).pack()

    def _chart(self, parent, fig):
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        widget = canvas.get_tk_widget()
        widget.configure(bg=WHITE, highlightthickness=0)
        widget.pack(fill="both", expand=True)
        widget._har_canvas_ref = canvas
        return canvas

    def _clear(self, parent):
        for child in parent.winfo_children():
            child.destroy()

    def _warn(self, parent, text):
        box = tk.Frame(parent, bg="#fff5e8", padx=14, pady=10)
        box.pack(fill="x", pady=(8, 14))
        self._label(box, "ℹ  " + text, 9, "#8c643b", bg="#fff5e8",
                    wraplength=820, justify="left").pack(anchor="w")

    def show_page(self, page):
        if self.processing:
            messagebox.showinfo("Inference in progress",
                                "The model is generating a prediction. Please change pages when it finishes.")
            return
        self.page = page
        self.page_title.configure(text=page)
        for name, button in self.page_buttons.items():
            button.configure(bg="#2b4b58" if name == page else NAVY,
                             fg=WHITE if name == page else "#e1edf1")
        self._clear(self.body)
        self.scroll.yview_moveto(0)
        content = tk.Frame(self.body, bg=BG, padx=30, pady=23)
        content.pack(fill="both", expand=True)
        self.content = content
        routes = {
            "Overview": self._overview,
            "Predict Activity": self._prediction_page,
            "Model Comparison": self._comparison_page,
            "Dataset Explorer": self._dataset_page,
            "About the Project": self._about_page,
        }
        routes[page]()

    def _kpi(self, parent, label, value, note):
        card = self._card(parent, padding=13)
        card.pack(side="left", fill="both", expand=True, padx=(0, 10))
        self._label(card, label.upper(), 8, SUB, "bold").pack(anchor="w")
        self._label(card, str(value), 20, NAVY, "bold").pack(anchor="w", pady=(4, 2))
        self._label(card, note, 9, TEAL, "bold").pack(anchor="w")

    def _overview(self):
        hero = tk.Frame(self.content, bg=NAVY, padx=27, pady=17)
        hero.pack(fill="x", pady=(0, 16))
        self._label(hero, "SMART SENSORS  •  DEEP LEARNING", 8, "#72d5c5", "bold", bg=NAVY).pack(anchor="w")
        self._label(hero, "Understand movement through data.", 21, WHITE, "bold", bg=NAVY).pack(
            anchor="w", pady=(7, 6))
        self._label(hero, "Recognizing 6 daily activities from smartphone accelerometer and gyroscope signals.",
                    10, "#c3d6e0", bg=NAVY).pack(anchor="w")
        best = max(self.metrics, key=lambda k: self.metrics[k]["f1_macro"]) if self.metrics else None
        row = tk.Frame(self.content, bg=BG)
        row.pack(fill="x", pady=(0, 4))
        self._kpi(row, "Dataset windows", f"{DOCUMENTED_TOTAL:,}", "UCI HAR dataset")
        self._kpi(row, "Activities", "6", "Human motion classes")
        self._kpi(row, "Models available", f"{len(self.available)} / 4", "Saved .keras checkpoints")
        self._kpi(row, "Best validation F1", format_pct(self.metrics[best]["f1_macro"]) if best else "—",
                  MODEL_META[best][0] if best else "No metrics yet")
        self._section(self.content, "Experiment snapshot", "Actual subject-disjoint validation metrics. Not final test scores.")
        row2 = tk.Frame(self.content, bg=BG)
        row2.pack(fill="x")
        left = self._card(row2)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        self._card_title(left, "Validation performance", "Accuracy and macro F1 for models with saved validation results")
        self._chart(left, model_comparison(self.metrics))
        right = self._card(row2)
        right.pack(side="left", fill="y")
        self._card_title(right, "Available architectures")
        for model_id in MODEL_ORDER:
            rr = tk.Frame(right, bg=WHITE)
            rr.pack(fill="x", pady=9)
            self._label(rr, MODEL_META[model_id][0], 10, NAVY, "bold").pack(side="left")
            self._label(rr, "READY" if model_id in self.available else "PENDING",
                        8, TEAL if model_id in self.available else SUB, "bold").pack(side="right", padx=(20, 0))
        self._section(self.content, "How the system works")
        row3 = tk.Frame(self.content, bg=BG)
        row3.pack(fill="x", pady=(0, 15))
        for number, title, info in [
            ("01", "Sensor windows", "128 time steps × 9 channels"),
            ("02", "Normalization", "Train-fitted channel statistics"),
            ("03", "Model inference", "Four neural architectures"),
            ("04", "Activity output", "Label + six probabilities"),
        ]:
            card = self._card(row3, 12)
            card.pack(side="left", fill="both", expand=True, padx=(0, 9))
            self._label(card, number, 14, TEAL, "bold").pack(anchor="w")
            self._label(card, title, 10, NAVY, "bold").pack(anchor="w", pady=(4, 3))
            self._label(card, info, 8, SUB, wraplength=180,
                        justify="left").pack(anchor="w")

    def _val(self):
        if self.validation is None:
            self.validation = dataset("val")
        return self.validation

    def _prediction_page(self):
        self._intro("Activity prediction",
                    "Choose a real validation window, select a trained model and classify the movement.")
        self._warn(self.content,
                   "Offline demo using already-normalized validation data. Confidence is not accuracy. "
                   "The final test set is not accessed.")
        if not self.available:
            self._warn(self.content, "No saved .keras models were found in saved_models/.")
            return
        try:
            x_val, y_val = self._val()
        except (OSError, ValueError) as exc:
            self._warn(self.content, f"Validation data missing: {exc}. Run preprocessing locally.")
            return

        controls = self._card(self.content, 18)
        controls.pack(fill="x", pady=(0, 14))
        bar = tk.Frame(controls, bg=WHITE)
        bar.pack(fill="x")
        ids = [k for k in MODEL_ORDER if k in self.available]
        display_names = [MODEL_META[k][0] for k in ids]
        preferred = max(ids, key=lambda k: self.metrics.get(k, {}).get("f1_macro", -1))
        self.selected_model = tk.StringVar(value=MODEL_META[preferred][0])
        self.selected_activity = tk.StringVar(value="All activities")
        self.position = tk.IntVar(value=1)
        for idx, (label, var, values, width) in enumerate([
            ("MODEL", self.selected_model, display_names, 29),
            ("ACTIVITY FILTER", self.selected_activity, ["All activities", *LABELS], 23),
        ]):
            column = tk.Frame(bar, bg=WHITE)
            column.pack(side="left", padx=(0, 22))
            self._label(column, label, 8, SUB, "bold").pack(anchor="w", pady=(0, 7))
            combo = ttk.Combobox(column, textvariable=var, values=values,
                                 width=width, state="readonly", style="Clean.TCombobox")
            combo.pack(anchor="w")
            if idx == 0:
                self.model_combo = combo
                combo.bind("<<ComboboxSelected>>", self._reset_prediction)
            else:
                self.activity_combo = combo
                combo.bind("<<ComboboxSelected>>", self._activity_changed)
        sample = tk.Frame(bar, bg=WHITE)
        sample.pack(side="left", padx=(0, 14))
        self._label(sample, "WINDOW #", 8, SUB, "bold").pack(anchor="w", pady=(0, 7))
        self.sample_spin = tk.Spinbox(sample, from_=1, to=len(y_val), textvariable=self.position,
                                      width=7, command=self._refresh_sample, font=(FONT, 11),
                                      relief="solid", bd=1)
        self.sample_spin.pack(anchor="w", ipady=4)
        self.sample_spin.bind("<Return>", self._refresh_sample)
        self.sample_spin.bind("<FocusOut>", self._refresh_sample)
        actions = tk.Frame(controls, bg=WHITE)
        actions.pack(fill="x", pady=(16, 0))
        self.random_btn = self._button(actions, "Random window", self._random_sample)
        self.random_btn.pack(side="left", padx=(0, 9))
        self.pred_btn = self._button(actions, "Predict activity", lambda: self._infer(False), primary=True)
        self.pred_btn.pack(side="left", padx=(0, 9))
        self.all_btn = self._button(actions, "Compare all models", lambda: self._infer(True))
        self.all_btn.pack(side="left")
        self.sample_note = self._label(actions, "", 9, SUB)
        self.sample_note.pack(side="right", padx=(8, 0))

        panels = tk.Frame(self.content, bg=BG)
        panels.pack(fill="x")
        sensor_card = self._card(panels)
        sensor_card.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self._card_title(sensor_card, "Sensor signal preview", "Real normalized measurements for the selected validation window")
        self.group = tk.StringVar(value="Body acceleration")
        groups = ttk.Combobox(sensor_card, textvariable=self.group,
                              values=("Body acceleration", "Body gyroscope", "Total acceleration"),
                              state="readonly", width=24, style="Clean.TCombobox")
        groups.pack(anchor="w", pady=(2, 10))
        groups.bind("<<ComboboxSelected>>", self._refresh_sample)
        self.signal_container = tk.Frame(sensor_card, bg=WHITE)
        self.signal_container.pack(fill="both", expand=True)
        result_card = self._card(panels)
        result_card.pack(side="left", fill="both", expand=True)
        self._card_title(result_card, "Prediction result", "Model output, confidence and ground truth")
        self.result_container = tk.Frame(result_card, bg=WHITE)
        self.result_container.pack(fill="both", expand=True)
        self._label(self.result_container, "Preparing your first prediction…",
                    10, SUB, wraplength=280, justify="left").pack(anchor="w", pady=30)

        compare_card = self._card(self.content)
        compare_card.pack(fill="x", pady=(14, 12))
        self._card_title(compare_card, "Same-window model comparison",
                         "Optional: evaluate every available model on the same 128 × 9 window.")
        self.compare_container = tk.Frame(compare_card, bg=WHITE)
        self.compare_container.pack(fill="x")
        self._label(self.compare_container, "Click Compare all models to see actual predictions.",
                    9, SUB).pack(anchor="w", pady=10)
        self._shown_sample_idx = None
        self._activity_changed()
        # Start with a real prediction so the result panel is not empty on launch.
        self.after(200, lambda: self._infer(False) if self.page == "Predict Activity" and not self.processing else None)

    def _eligible(self):
        _, y_val = self._val()
        activity = self.selected_activity.get()
        return np.arange(len(y_val)) if activity == "All activities" else np.flatnonzero(y_val == LABELS.index(activity))

    def _activity_changed(self, _event=None):
        self.position.set(1)
        self._refresh_sample()

    def _reset_prediction(self, _event=None):
        """Never display results for a previously selected model or window."""
        if not hasattr(self, "result_container") or self.processing:
            return
        self._clear(self.result_container)
        self._label(self.result_container, "Press Predict activity to analyze this window.",
                    10, SUB, wraplength=285, justify="left").pack(anchor="w", pady=22)
        self._clear(self.compare_container)
        self._label(self.compare_container, "Compare all models to inspect their predictions on this window.",
                    9, SUB).pack(anchor="w", pady=8)

    def _chosen(self):
        eligible = self._eligible()
        if len(eligible) == 0:
            raise ValueError("No validation windows for this activity")
        try:
            pos = int(self.position.get())
        except (tk.TclError, ValueError):
            pos = 1
        pos = min(max(1, pos), len(eligible))
        self.position.set(pos)
        self.sample_spin.configure(to=len(eligible))
        return int(eligible[pos-1])

    def _random_sample(self):
        eligible = self._eligible()
        if len(eligible):
            self.position.set(random.randint(1, len(eligible)))
            self._refresh_sample()

    def _refresh_sample(self, _event=None):
        if self.processing:
            return
        try:
            idx = self._chosen()
            if self._shown_sample_idx != idx:
                self._shown_sample_idx = idx
                self._reset_prediction()
            x_val, y_val = self._val()
            self._clear(self.signal_container)
            self._chart(self.signal_container, signals(x_val[idx], self.group.get()))
            self.sample_note.configure(text=f"True: {LABELS[int(y_val[idx])]} · sample #{idx+1}")
        except (OSError, ValueError, tk.TclError) as exc:
            self.sample_note.configure(text=f"Sample error: {exc}")

    def _infer(self, all_models: bool):
        if self.processing:
            return
        try:
            idx = self._chosen()
            x_val, y_val = self._val()
            sample = x_val[idx].copy()
            actual = int(y_val[idx])
            key = self.selected_model.get()
            model_id = next(k for k in self.available if MODEL_META[k][0] == key)
            ids = [k for k in MODEL_ORDER if k in self.available] if all_models else [model_id]
        except (OSError, ValueError, StopIteration, tk.TclError) as exc:
            messagebox.showerror("Input problem", str(exc))
            return
        self.processing = True
        self.pred_btn.configure(state="disabled")
        self.all_btn.configure(state="disabled")
        self.random_btn.configure(state="disabled")
        self.model_combo.configure(state="disabled")
        self.activity_combo.configure(state="disabled")
        self.sample_spin.configure(state="disabled")
        self._clear(self.result_container)
        self._label(self.result_container, "Running model inference…", 10, TEAL, "bold").pack(
            anchor="w", pady=25)

        def worker():
            try:
                outputs = {mid: predict(mid, sample) for mid in ids}
                self.tasks.put(("ok", (outputs, model_id, actual, idx)))
            except Exception as exc:
                self.tasks.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self.after(90, self._poll)

    def _poll(self):
        try:
            status, payload = self.tasks.get_nowait()
        except queue.Empty:
            if self.winfo_exists():
                self.after(90, self._poll)
            return
        self.processing = False
        for widget in (self.pred_btn, self.all_btn, self.random_btn, self.sample_spin):
            widget.configure(state="normal")
        self.model_combo.configure(state="readonly")
        self.activity_combo.configure(state="readonly")
        if status == "error":
            self._clear(self.result_container)
            self._label(self.result_container, "Inference failed. See error details.", 10, "#a34141").pack(anchor="w")
            messagebox.showerror("Inference error", payload)
        else:
            outputs, selected, actual, idx = payload
            self._show_result(outputs, selected, actual, idx)

    def _show_result(self, outputs, selected, actual, idx):
        self._clear(self.result_container)
        first = outputs.get(selected) or next(iter(outputs.values()))
        predicted_id = int(first["class_ids"][0])
        predicted_name = LABELS[predicted_id]
        confidence = float(first["confidence"][0])
        correct = predicted_id == actual

        # High-contrast outcome banner: clear even from a few metres away.
        color = "#087f64" if correct else "#aa3841"
        surface = "#d9f3e8" if correct else "#ffe5e6"
        headline = "✓  CORRECT PREDICTION" if correct else "✕  INCORRECT PREDICTION"
        banner = tk.Frame(self.result_container, bg=surface,
                          highlightthickness=1, highlightbackground=color)
        banner.pack(fill="x", pady=(3, 12))
        self._label(banner, headline, 13, color, "bold", bg=surface).pack(
            anchor="w", padx=13, pady=(10, 4))
        self._label(
            banner, f"Model: {MODEL_META[selected][0]}",
            9, TEXT, bg=surface).pack(anchor="w", padx=13, pady=(0, 10))

        details = tk.Frame(self.result_container, bg=WHITE)
        details.pack(fill="x", pady=(0, 10))
        left = tk.Frame(details, bg=WHITE)
        left.pack(side="left", fill="x", expand=True)
        self._label(left, "PREDICTED ACTIVITY", 9, SUB, "bold").pack(anchor="w")
        self._label(left, predicted_name, 18, NAVY, "bold").pack(anchor="w", pady=(4, 2))
        self._label(left, f"{confidence:.1%} confidence", 13, color, "bold").pack(anchor="w")
        right = tk.Frame(details, bg=WHITE)
        right.pack(side="left", fill="x", expand=True)
        self._label(right, "ACTUAL ACTIVITY", 9, SUB, "bold").pack(anchor="w")
        self._label(right, LABELS[actual], 14, NAVY, "bold").pack(anchor="w", pady=(4, 2))
        self._label(right, f"Validation window #{idx+1}", 9, SUB).pack(anchor="w")

        self._label(self.result_container, "CLASS PROBABILITIES", 9, SUB, "bold").pack(anchor="w")
        self._chart(self.result_container, probabilities(first["probabilities"][0]))
        self._clear(self.compare_container)
        if len(outputs) > 1:
            columns = ("Model", "Prediction", "Confidence", "Match")
            tree = ttk.Treeview(self.compare_container, columns=columns, show="headings",
                                height=len(outputs), style="Clean.Treeview")
            for col in columns:
                tree.heading(col, text=col)
                tree.column(col, width=200 if col in ("Model", "Prediction") else 115,
                            anchor="w", stretch=True)
            for model_id in MODEL_ORDER:
                if model_id not in outputs:
                    continue
                output = outputs[model_id]
                pred = int(output["class_ids"][0])
                tree.insert("", "end", values=(
                    MODEL_META[model_id][0], LABELS[pred], f'{float(output["confidence"][0]):.1%}',
                    "✓ Correct" if pred == actual else "✕ Incorrect",
                ), tags=("good",) if pred == actual else ("wrong",))
            tree.tag_configure("good", foreground="#087f64", font=(FONT, 10, "bold"))
            tree.tag_configure("wrong", foreground="#aa3841", font=(FONT, 10, "bold"))
            tree.pack(fill="x", pady=8)
        else:
            self._label(self.compare_container,
                        f"Prediction generated for validation sample #{idx+1}. "
                        "Click Compare all models to see the other architectures.",
                        10, SUB).pack(anchor="w", pady=10)

    def _comparison_page(self):
        self.metrics = validation_metrics()
        self._intro("Model comparison",
                    "Compare training experiments using the same subject-disjoint validation split.")
        self._warn(self.content, "Validation metrics only. Final test accuracy is kept separate for the frozen evaluation.")
        if not self.metrics:
            self._warn(self.content,
                       "No local metrics_val.json files yet. Train the models on the processed data first.")
            return
        summary = self._card(self.content)
        summary.pack(fill="x")
        self._card_title(summary, "Validation leaderboard", "Accuracy and macro F1 are calculated over 1,473 validation windows.")
        self._chart(summary, model_comparison(self.metrics))
        self._section(self.content, "Detailed results")
        tabcard = self._card(self.content)
        tabcard.pack(fill="x", pady=(0, 12))
        cols = ("Model", "Accuracy", "Macro F1", "Macro Precision", "Parameters")
        tree = ttk.Treeview(tabcard, columns=cols, show="headings",
                            height=len(self.metrics), style="Clean.Treeview")
        for col in cols:
            tree.heading(col, text=col)
            tree.column(col, width=170, stretch=True, anchor="w")
        for key in MODEL_ORDER:
            if key not in self.metrics:
                continue
            metric = self.metrics[key]
            count = model_parameters(key)
            tree.insert("", "end", values=(MODEL_META[key][0],
                        format_pct(metric["accuracy"]), format_pct(metric["f1_macro"]),
                        format_pct(metric["precision_macro"]), f"{count:,}" if count else "—"))
        tree.pack(fill="x")
        selector = tk.Frame(self.content, bg=BG)
        selector.pack(fill="x", pady=(8, 12))
        self._label(selector, "Inspect model:", 10, NAVY, "bold").pack(side="left", padx=(0, 10))
        display = [MODEL_META[k][0] for k in MODEL_ORDER if k in self.metrics]
        self.detail_var = tk.StringVar(value=display[0])
        self.detail_combo = ttk.Combobox(selector, textvariable=self.detail_var,
                                          values=display, state="readonly", width=32,
                                          style="Clean.TCombobox")
        self.detail_combo.pack(side="left")
        self.detail_combo.bind("<<ComboboxSelected>>", lambda _e: self._detail())
        self.detail_host = tk.Frame(self.content, bg=BG)
        self.detail_host.pack(fill="both", expand=True)
        self._detail()

    def _detail(self):
        self._clear(self.detail_host)
        model_id = next(k for k in self.metrics if MODEL_META[k][0] == self.detail_var.get())
        row = tk.Frame(self.detail_host, bg=BG)
        row.pack(fill="x")
        c1 = self._card(row)
        c1.pack(side="left", fill="both", expand=True, padx=(0, 12))
        self._card_title(c1, "Confusion matrix", "True class (rows) × predicted class (columns)")
        self._chart(c1, confusion(self.metrics[model_id]["confusion_matrix"]))
        c2 = self._card(row)
        c2.pack(side="left", fill="both", expand=True)
        self._card_title(c2, "Learning curves", "Training and validation accuracy")
        history = model_history(model_id)
        if history is not None:
            self._chart(c2, learning_curves(history))
        else:
            self._label(c2, "Training history not available locally.", 10, SUB).pack(pady=25)

    def _dataset_page(self):
        self._intro("Dataset explorer", "Understand the signals and preprocessing behind every prediction.")
        self._warn(self.content, "Only train and validation tensors are loaded here. Official test samples stay held out.")
        try:
            x_train, y_train = dataset("train")
            x_val, y_val = self._val()
        except (OSError, ValueError) as exc:
            self._warn(self.content, f"Processed dataset unavailable: {exc}")
            return
        row = tk.Frame(self.content, bg=BG)
        row.pack(fill="x", pady=(0, 14))
        self._kpi(row, "Training", f"{len(y_train):,}", "17 subjects")
        self._kpi(row, "Validation", f"{len(y_val):,}", "4 unseen subjects")
        self._kpi(row, "Final test", f"{DOCUMENTED_TEST_COUNT:,}", "9 official subjects · held out")
        plot = self._card(self.content)
        plot.pack(fill="x")
        self._card_title(plot, "Activity distribution", "Train and validation data only")
        self._chart(plot, distribution(np.concatenate([y_train, y_val])))
        self._section(self.content, "A closer look at the signals")
        sample_card = self._card(self.content)
        sample_card.pack(fill="x", pady=(0, 12))
        top = tk.Frame(sample_card, bg=WHITE)
        top.pack(fill="x")
        self._label(top, "Sample class", 9, SUB, "bold").pack(side="left", padx=(0, 10))
        sample_activity = tk.StringVar(value=LABELS[0])
        choose = ttk.Combobox(top, textvariable=sample_activity, values=LABELS,
                               state="readonly", width=23, style="Clean.TCombobox")
        choose.pack(side="left")
        chart_host = tk.Frame(sample_card, bg=WHITE)
        chart_host.pack(fill="x", pady=(10, 0))

        def update_chart(_event=None):
            self._clear(chart_host)
            matches = np.flatnonzero(y_val == LABELS.index(sample_activity.get()))
            if len(matches):
                self._chart(chart_host, signals(x_val[int(matches[0])], "Body acceleration"))

        choose.bind("<<ComboboxSelected>>", update_chart)
        update_chart()
        method = self._card(self.content)
        method.pack(fill="x")
        self._card_title(method, "Preprocessing in the project")
        for s in [
            "• 128 samples per window at 50 Hz (2.56 seconds).",
            "• Nine inertial channels: total_acc, body_acc, body_gyro (x, y, z each).",
            "• Validation subjects are separate from training subjects.",
            "• Per-channel mean and standard deviation fitted on training data only.",
            "• No re-normalization of already processed samples during inference.",
        ]:
            self._label(method, s, 10, TEXT).pack(anchor="w", pady=4)

    def _about_page(self):
        self._intro("Project & methodology", "The research design behind the HAR prediction system.")
        self._warn(self.content, "This is a prerecorded-sensor classification system, not live camera recognition.")
        parts = [
            ("01", "The problem", "Classify walking, walking upstairs, walking downstairs, sitting, standing or laying "
             "using 128 time steps from nine accelerometer and gyroscope channels."),
            ("02", "Data preparation", "UCI HAR contains 10,299 windows. Split subjects into train (17), validation (4) "
             "and official test (9). Fit normalization on training only."),
            ("03", "Our experiments", "Compare CNN, LSTM, CNN-LSTM and an improved CNN-BiLSTM. "
             "Use the same prepared signals and evaluate on the same validation windows."),
            ("04", "Scientific evaluation", "Select architectures and settings using validation macro F1. "
             "Keep final test metrics separate until the choices are frozen."),
            ("05", "What the demo proves", "Each displayed activity prediction comes from a real saved Keras model. "
             "A softmax confidence score is not the same as whole-dataset accuracy."),
        ]
        for num, title, desc in parts:
            row = self._card(self.content)
            row.pack(fill="x", pady=(0, 10))
            numlabel = self._label(row, num, 16, TEAL, "bold")
            numlabel.pack(side="left", padx=(0, 20))
            column = tk.Frame(row, bg=WHITE)
            column.pack(side="left", fill="x", expand=True)
            self._label(column, title, 12, NAVY, "bold").pack(anchor="w")
            self._label(column, desc, 10, SUB, wraplength=720,
                        justify="left").pack(anchor="w", pady=(5, 0))


def main():
    app = HARStudio()
    app.mainloop()


if __name__ == "__main__":
    main()
