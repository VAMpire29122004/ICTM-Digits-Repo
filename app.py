# -*- coding: utf-8 -*-
"""ICTM-Digits v2: OGs (Traditional ML) vs NewGen (Neural Nets).
Draw a digit -> every available model predicts -> tell us what you drew -> see which team won.
All logic that doesn't need Streamlit lives in core.py."""

import uuid
from pathlib import Path

import gspread
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from google.oauth2.service_account import Credentials
from streamlit_drawable_canvas import st_canvas

import core
from core import REGISTRY, SPEC_BY_KEY, TEAM_NG, TEAM_OG, TEAMS

st.set_page_config(page_title="OGs vs NewGen: Digit Battle", layout="wide")

SHEET_NAME = "MNIST_Feedback_Data"   # same spreadsheet as v1; v2 writes to its own worksheet
WORKSHEET = "v2_all_models"
STROKE_WIDTH = 22                    # v1 used 15 (~1.5 px at 28x28); MNIST strokes are ~2-3 px
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "Models_on_app" if (BASE_DIR / "Models_on_app").is_dir() else BASE_DIR


# ------------------------------------------------------------------ models
@st.cache_resource
def get_models():
    return core.load_models(MODELS_DIR)


loaded, load_errors = get_models()


# ------------------------------------------------------------------ Google Sheets
@st.cache_resource
def get_gsheet_client():
    scopes = ["https://www.googleapis.com/auth/spreadsheets",
              "https://www.googleapis.com/auth/drive"]
    creds = Credentials.from_service_account_info(st.secrets["gcp_service_account"], scopes=scopes)
    return gspread.authorize(creds)


def get_worksheet(create=False):
    spreadsheet = get_gsheet_client().open(SHEET_NAME)
    try:
        return spreadsheet.worksheet(WORKSHEET)
    except gspread.exceptions.WorksheetNotFound:
        if not create:
            return None
        return spreadsheet.add_worksheet(title=WORKSHEET, rows=2000, cols=40)


def log_round(row_dict):
    """Append one drawing (+ all model predictions) as a single row. New models add new columns."""
    try:
        ws = get_worksheet(create=True)
        header = ws.row_values(1)
        new_header, row = core.align_row(header, row_dict)
        if new_header != header:
            if len(new_header) > ws.col_count:
                ws.add_cols(len(new_header) - ws.col_count)
            ws.update(range_name="A1", values=[new_header])
        ws.append_row(row, value_input_option="RAW")
        return True
    except gspread.exceptions.SpreadsheetNotFound:
        st.error(f"Could not find the Sheet '{SHEET_NAME}'. Did you share it with the bot email?")
        return False
    except Exception as e:  # noqa: BLE001
        if "200" in str(e):   # same quirk handling as v1
            return True
        st.error(f"Failed to log data: {e}")
        return False


@st.cache_data(ttl=60)
def load_log_df():
    ws = get_worksheet()
    if ws is None:
        return None
    values = ws.get_all_values()
    if len(values) < 2:
        return None
    header = values[0]
    rows = [r + [""] * (len(header) - len(r)) for r in values[1:]]
    return pd.DataFrame(rows, columns=header)


# ------------------------------------------------------------------ session state
st.session_state.setdefault("session_id", uuid.uuid4().hex[:12])
st.session_state.setdefault("canvas_key", 0)
st.session_state.setdefault("round_id", 0)
st.session_state.setdefault("round", None)      # {"gray28": ndarray, "preds": {...}, "mode": str}
st.session_state.setdefault("flash", None)

# ------------------------------------------------------------------ sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Choose a page:", ["✍️ Draw & Battle", "🏆 Scoreboard", "🎨 Community Gallery"])
st.sidebar.caption(f"Models loaded: {len(loaded)} / {len(REGISTRY)}  ·  app {core.APP_VERSION}")
if load_errors:
    with st.sidebar.expander("⚠️ Models that failed to load"):
        for k, msg in load_errors.items():
            st.write(f"**{SPEC_BY_KEY[k].name}**: {msg}")


# ------------------------------------------------------------------ inspectors ("look inside a model")
def _heatmap(arr, cmap):
    fig, ax = plt.subplots()
    cax = ax.imshow(arr, cmap=cmap, interpolation="nearest")
    fig.colorbar(cax)
    st.pyplot(fig)
    plt.close(fig)


def inspect_model(spec, model, gray28, pred):
    x28 = np.asarray(gray28, dtype=np.float32) / 255.0
    if spec.key == "rf":
        st.markdown("**What the Forest is looking at** (pixel importance across all trees)")
        _heatmap(model.feature_importances_.reshape(28, 28), "hot")
    elif spec.key in ("l1", "en"):
        coef = getattr(model, "coef_", None)
        if coef is not None and np.ndim(coef) == 2:
            st.markdown(f"**Pixel weights this model uses to vote for “{pred.label}”** (red = for, blue = against)")
            _heatmap(coef[pred.label].reshape(28, 28), "coolwarm")
        else:
            st.info("No per-class weights available for this model.")
    elif spec.kind == "sklearn":
        st.info("This model has no simple built-in picture. It compares your drawing "
                "(after a pixel-position-based summary) with what it learned from 60,000 MNIST digits.")
    else:
        try:
            _inspect_keras(spec, model, x28)
        except Exception as e:  # noqa: BLE001
            st.warning(f"Could not visualise this network: {e}")


def _inspect_keras(spec, model, x28):
    from tensorflow.keras.models import Model
    shape = core.keras_input_shape(model)
    x_in = x28.reshape((1,) + shape)
    conv_layers = [l for l in model.layers if "conv2d" in l.name.lower()]
    for i, conv in enumerate(conv_layers[:2]):
        st.markdown(f"**Feature maps: {conv.name}**")
        fm = np.asarray(Model(inputs=model.inputs, outputs=conv.output)([x_in], training=False))
        n_filters, cols = fm.shape[-1], 8
        rows = -(-n_filters // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5), squeeze=False)
        for j, ax in enumerate(axes.flat):
            if j < n_filters:
                ax.imshow(fm[0, :, :, j], cmap="viridis")
            ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)
    st.markdown("**Neuron activations in the dense layers**")
    x = x_in
    for i, layer in enumerate(model.layers):
        x = layer(x)
        a = np.asarray(x)
        if a.ndim == 2:
            st.caption(f"Layer {i + 1}: {layer.name} ({a.shape[-1]} neurons)")
            st.bar_chart(a[0])


# ------------------------------------------------------------------ team panels
def render_team(team, preds, label):
    specs = [s for s in REGISTRY if s.team == team and s.key in preds]
    correct, n = core.team_scores(preds, label)[team] if label is not None else (None, len(specs))
    st.markdown(f"### {'🏛️' if team == TEAM_OG else '🚀'} {team}")
    if label is not None and n:
        st.metric("Models correct", f"{correct} / {n}")
    for s in specs:
        p = preds[s.key]
        mark = "" if label is None else ("✅ " if p.label == int(label) else "❌ ")
        conf = f" · {p.confidence:.0%} sure" if p.confidence is not None else ""
        params = core.param_count(s, loaded[s.key])
        extra = f" ({params:,} weights)" if params else ""
        st.markdown(f"{mark}**{s.name}**{extra} → **{p.label}**{conf}")


# ==================================================================
# PAGE 1: DRAW & BATTLE
# ==================================================================
if page == "✍️ Draw & Battle":
    st.markdown("### 🏛️ OGs vs 🚀 NewGen: who can read your handwriting?")
    st.caption("Draw a digit (0-9). The OGs (traditional ML) and NewGen (neural networks) all read it, "
               "then you tell us what you drew and see who won.")

    if st.session_state.flash:
        st.success(st.session_state.flash)
        st.session_state.flash = None
    if not loaded:
        st.error("No models could be loaded. Check the sidebar for details.")
        st.stop()

    col1, col2 = st.columns([1, 2])

    with col1:
        canvas_result = st_canvas(
            fill_color="black", stroke_width=STROKE_WIDTH, stroke_color="white",
            background_color="black", height=280, width=280, drawing_mode="freedraw",
            key=f"canvas_{st.session_state.canvas_key}", return_image_data=True,
        )
        challenge = st.toggle("🎯 Challenge mode: try to fool both teams")
        if st.button("Predict Digit", type="primary"):
            if canvas_result.image_data is None:
                st.warning("Draw a digit first!")
            else:
                gray28 = core.preprocess_canvas(canvas_result.image_data)
                if gray28.max() == 0:
                    st.warning("The pad is empty. Draw a digit first!")
                else:
                    st.session_state.round_id += 1          # fresh label picker for every prediction
                    st.session_state.round = {
                        "gray28": gray28,
                        "preds": core.predict_all(loaded, gray28),
                        "mode": "challenge" if challenge else "natural",
                    }

    rnd = st.session_state.round

    with col2:
        if not rnd:
            st.info("Draw a digit on the pad and press **Predict Digit**. The results appear here.")
        else:
            preds = rnd["preds"]

            # ---- Step 1: label + save, right at the top of the results ----
            st.markdown("**What digit did you draw?**")
            label = st.radio("What digit did you draw?", list(range(10)), index=None, horizontal=True,
                             key=f"label_{st.session_state.canvas_key}_{st.session_state.round_id}",
                             label_visibility="collapsed")
            c_save, c_skip, _ = st.columns([2, 1, 3])
            if c_save.button("💾 Save & next drawing", type="primary", disabled=label is None):
                row = core.build_log_row(session_id=st.session_state.session_id, mode=rnd["mode"],
                                         stroke_width=STROKE_WIDTH, label=label,
                                         gray28=rnd["gray28"], preds=preds)
                if log_round(row):
                    st.session_state.flash = "Saved! Thank you for helping the research 🙌"
                    st.session_state.round = None
                    st.session_state.canvas_key += 1
                    st.rerun()
            if c_skip.button("Discard"):
                st.session_state.round = None
                st.session_state.canvas_key += 1
                st.rerun()
            st.caption("Saved anonymously for a research project: your drawing, your label and every model's answer.")

            # ---- Step 2: who won ----
            if label is not None:
                winner = core.round_winner(core.team_scores(preds, label))
                if winner is None:
                    st.info("🤝 It's a draw this round!")
                elif winner == TEAM_OG:
                    st.success("🏛️ The OGs win this round!")
                else:
                    st.success("🚀 NewGen wins this round!")
            else:
                st.caption("Pick the digit you drew to reveal which team got it right.")

            left, right = st.columns(2)
            with left:
                render_team(TEAM_OG, preds, label)
            with right:
                render_team(TEAM_NG, preds, label)

            # ---- Step 3 (optional): look inside ----
            with st.expander("🔍 Look inside a model"):
                options = [s.key for s in REGISTRY if s.key in preds]
                pick = st.selectbox("Choose a model", options, index=None,
                                    format_func=lambda k: SPEC_BY_KEY[k].name)
                if pick:
                    inspect_model(SPEC_BY_KEY[pick], loaded[pick], rnd["gray28"], preds[pick])

# ==================================================================
# PAGE 2: SCOREBOARD
# ==================================================================
elif page == "🏆 Scoreboard":
    st.title("🏆 Scoreboard: OGs vs NewGen")
    try:
        df = load_log_df()
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load the scoreboard: {e}")
        st.stop()
    if df is None:
        st.info("No drawings logged yet. Be the first to play!")
    else:
        include_challenge = st.checkbox("Include challenge-mode drawings", value=False)
        S = core.summarize(df, include_challenge)
        if S["n"] == 0:
            st.info("No labelled drawings match yet.")
        else:
            st.metric("Drawings", S["n"])
            c1, c2 = st.columns(2)
            for col, team in zip((c1, c2), TEAMS):
                t = S["teams"][S["teams"]["team"] == team]
                if len(t):
                    col.metric(f"{team}: average share of models correct", f"{t.iloc[0]['avg_correct']:.1%}")
            r = S["rounds"]
            if r:
                st.write(f"**Rounds won:** OGs {r['og_wins']} · NewGen {r['ng_wins']} · draws {r['draws']} (of {r['total']})")

            st.subheader("By family")
            fam = S["families"].copy()
            fam["avg_correct"] = fam["avg_correct"].map("{:.1%}".format)
            st.dataframe(fam.rename(columns={"avg_correct": "avg share correct"}), hide_index=True)

            st.subheader("By model (95% Wilson interval)")
            m = S["models"].sort_values("accuracy", ascending=False).copy()
            st.bar_chart(m.set_index("model")["accuracy"])
            m["accuracy"] = m["accuracy"].map("{:.1%}".format)
            m["95% CI"] = [f"{lo:.0%} – {hi:.0%}" for lo, hi in zip(S["models"].loc[m.index, "ci_low"], S["models"].loc[m.index, "ci_high"])]
            st.dataframe(m[["model", "team", "family", "n", "correct", "accuracy", "95% CI"]],
                         hide_index=True)
            st.caption("With few drawings the intervals are wide. Don't read much into small gaps.")

# ==================================================================
# PAGE 3: COMMUNITY GALLERY
# ==================================================================
else:
    st.title("🎨 Community Gallery")
    st.write("How other people drew their digits and how each team did.")
    f1, f2, f3 = st.columns(3)
    digit_filter = f1.selectbox("Filter by digit:", ["All"] + [str(i) for i in range(10)])
    mode_filter = f2.selectbox("Mode:", ["All", "natural", "challenge"])
    limit = f3.slider("Number of drawings:", 12, 200, 24, 12)

    if st.button("Load Recent Drawings", type="primary"):
        with st.spinner("Fetching from the lab records..."):
            try:
                df = load_log_df()
                if df is None:
                    st.info("The gallery is empty! Be the first to draw a digit.")
                else:
                    d = df
                    if digit_filter != "All":
                        d = d[d["label"].astype(str).str.strip() == digit_filter]
                    if mode_filter != "All" and "mode" in d.columns:
                        d = d[d["mode"] == mode_filter]
                    d = d.tail(limit).iloc[::-1]
                    if d.empty:
                        st.info("No drawings match your filters.")
                    cols = st.columns(4)
                    for i, (_, row) in enumerate(d.iterrows()):
                        try:
                            pix = core.json_to_pixels(row["pixels"])
                            preds = {s.key: core.Prediction(int(row[f"pred_{s.key}"]))
                                     for s in REGISTRY if str(row.get(f"pred_{s.key}", "")).strip() != ""}
                            sc = core.team_scores(preds, int(row["label"]))
                        except Exception:  # noqa: BLE001
                            continue
                        with cols[i % 4]:
                            st.image(np.kron(pix, np.ones((6, 6), dtype=np.uint8)), width=140, clamp=True)
                            st.write(f"**Drawn as: {row['label']}**" + ("  🎯" if row.get("mode") == "challenge" else ""))
                            st.caption(f"OGs {sc[TEAM_OG][0]}/{sc[TEAM_OG][1]} · NewGen {sc[TEAM_NG][0]}/{sc[TEAM_NG][1]}")
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not load gallery: {e}")
