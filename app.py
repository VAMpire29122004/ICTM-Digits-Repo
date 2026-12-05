# -*- coding: utf-8 -*-
"""OGs vs NewGen: can you fool the machines?   (ICTM-Digits v2.1)

Flow: draw a digit -> say which digit you drew -> hit Battle -> 13 models reveal their answers.
The label is committed BEFORE the models answer, so what you see can't bias what you pick.
Logic lives in core.py (models, scoring) and storage.py (Google Sheets, rate limits)."""

import hmac
import html
import time
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from streamlit_drawable_canvas import st_canvas

import core
import storage
from core import REGISTRY, SPEC_BY_KEY, TEAM_NG, TEAM_OG

st.set_page_config(page_title="OGs vs NewGen: can you fool the machines?", page_icon="✍️",
                   layout="wide", initial_sidebar_state="collapsed")

if getattr(core, "APP_VERSION", None) != "v2.1":
    st.error("Setup problem: core.py in the repository is out of date. Please upload the v2.1 core.py.")
    st.stop()

# ------------------------------------------------------------------ config
SHEET_NAME = "MNIST_Feedback_Data"   # only used if no `gsheet_id` secret is set
WORKSHEET = "v2_all_models"
STROKE_WIDTH = 22
APP_URL = "https://ictm-digits-app.streamlit.app"
REPO_URL = ""                        # optional: your GitHub link, shown on the About page
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "Models_on_app" if (BASE_DIR / "Models_on_app").is_dir() else BASE_DIR
NAV = ["⚔️ Battle", "🏆 Leaderboard", "🖼️ Gallery", "ℹ️ About"]

st.markdown("""
<style>
.block-container {padding-top: 4.5rem; max-width: 1200px;}
.hero h1 {font-size: 2.1rem; margin: 0 0 .2rem 0; line-height: 1.15;}
.hero p {opacity: .8; margin: 0 0 .6rem 0;}
.pill {display:inline-block; padding:.15rem .7rem; border-radius:999px; font-size:.85rem; margin-right:.4rem;
       background: rgba(128,128,128,.16);}
.team-card {border-radius: 14px; padding: .8rem 1rem; margin-bottom: .6rem; background: rgba(128,128,128,.08);
            border-left: 6px solid var(--c);}
.team-card.og {--c: #d97706;} .team-card.ng {--c: #7c3aed;}
.team-title {font-weight: 700; font-size: 1.05rem;}
.team-score {font-size: 2rem; font-weight: 800; line-height: 1.1;}
.bar {height: 10px; border-radius: 6px; background: rgba(128,128,128,.25); margin: .35rem 0 .6rem 0; overflow: hidden;}
.bar > div {height: 100%; background: var(--c); border-radius: 6px;}
.mrow {display:flex; justify-content:space-between; align-items:center; padding:.18rem 0;
       border-top: 1px solid rgba(128,128,128,.18); font-size:.92rem;}
.mrow .g {font-weight: 800; font-size: 1.1rem; min-width: 1.6rem; text-align: right;}
.mrow .sub {opacity:.6; font-size:.75rem;}
.tier {font-size: 1.5rem; font-weight: 800; margin: .2rem 0 .6rem 0;}
.counter {text-align:center; padding:.6rem; border-radius:12px; background: rgba(128,128,128,.08);}
.counter b {font-size: 1.6rem; display:block;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ resources
@st.cache_resource
def get_models():
    return core.load_models(MODELS_DIR)


@st.cache_resource
def get_store():
    secrets = st.secrets
    return storage.Store(dict(secrets["gcp_service_account"]), sheet_id=secrets.get("gsheet_id"),
                         sheet_name=SHEET_NAME, worksheet=WORKSHEET)


@st.cache_resource
def get_logger():
    return storage.LogQueue(get_store()).start()


def safe_logger():
    try:
        return get_logger()
    except Exception as e:  # noqa: BLE001   (details go to the server log, never to visitors)
        print("[app] logging unavailable:", type(e).__name__, flush=True)
        return None


def is_admin():
    try:
        key = str(st.secrets.get("admin_key", ""))
    except Exception:  # noqa: BLE001
        return False
    given = st.query_params.get("admin", "")
    return bool(key) and hmac.compare_digest(str(given), key)


@st.cache_data(ttl=60, show_spinner=False)
def load_board():
    try:
        return get_store().scoreboard_df()
    except Exception as e:  # noqa: BLE001
        print("[app] board read failed:", type(e).__name__, flush=True)
        return None


@st.cache_data(ttl=60, show_spinner=False)
def load_recent():
    try:
        return get_store().recent_rows(250)
    except Exception as e:  # noqa: BLE001
        print("[app] recent read failed:", type(e).__name__, flush=True)
        return None


@st.cache_data(ttl=120, show_spinner=False)
def load_approved():
    try:
        return get_store().approved_rows(40)
    except Exception as e:  # noqa: BLE001
        print("[app] approved read failed:", type(e).__name__, flush=True)
        return None


loaded, load_errors = get_models()
ss = st.session_state
ss.setdefault("session_id", uuid.uuid4().hex[:12])
ss.setdefault("canvas_key", 0)
ss.setdefault("result", None)
ss.setdefault("gate", {})
ss.setdefault("stats", dict(battles=0, fooled=0, best=0, og_wins=0, ng_wins=0))


# ------------------------------------------------------------------ rendering helpers
def team_card(team, preds, label):
    cls = "og" if team == TEAM_OG else "ng"
    icon = "🏛️" if team == TEAM_OG else "🚀"
    specs = [s for s in REGISTRY if s.team == team and s.key in preds]
    correct, n = core.team_scores(preds, label)[team]
    pct = int(100 * correct / n) if n else 0
    rows = []
    for s in specs:
        p = preds[s.key]
        ok = p.label == int(label)
        conf = f"{p.confidence:.0%} sure" if p.confidence is not None else ""
        params = core.param_count(s, loaded[s.key])
        sub = " · ".join(x for x in [f"{params:,} weights" if params else "", conf] if x)
        rows.append(f'<div class="mrow"><span>{"✅" if ok else "❌"} {html.escape(s.name)}'
                    f'<br><span class="sub">{html.escape(sub)}</span></span><span class="g">{p.label}</span></div>')
    return (f'<div class="team-card {cls}"><div class="team-title">{icon} {html.escape(team)}</div>'
            f'<div class="team-score">{correct}/{n}</div><div class="bar"><div style="width:{pct}%"></div></div>'
            f'{"".join(rows)}</div>')


def stats_snapshot():
    df = load_board()
    if df is None or df.empty:
        return None
    S = core.summarize(df, include_challenge=False)
    tab = core.n_correct_table(df)
    return dict(total=len(df), S=S, fooled_all=int(((tab.n_models > 0) & (tab.n_correct == 0)).sum()))


def counters():
    snap = stats_snapshot()
    if not snap:
        st.caption("Be the first to battle: the global scoreboard fills as people play.")
        return
    S = snap["S"]
    t = {r["team"]: r["avg_correct"] for _, r in S["teams"].iterrows()} if S["n"] else {}
    c = st.columns(4)
    items = [("Battles played", f"{snap['total']:,}"),
             ("🏛️ OGs read correctly", f"{t.get(TEAM_OG, 0):.0%}" if t else "-"),
             ("🚀 NewGen read correctly", f"{t.get(TEAM_NG, 0):.0%}" if t else "-"),
             ("Fooled ALL models", f"{snap['fooled_all']:,}")]
    for col, (label, value) in zip(c, items):
        col.markdown(f'<div class="counter"><b>{value}</b>{html.escape(label)}</div>', unsafe_allow_html=True)


def inspect_model(spec, model, gray28, pred):
    x28 = np.asarray(gray28, dtype=np.float32) / 255.0

    def heat(arr, cmap):
        fig, ax = plt.subplots()
        cax = ax.imshow(arr, cmap=cmap, interpolation="nearest")
        fig.colorbar(cax)
        st.pyplot(fig)
        plt.close(fig)

    if spec.key == "rf":
        st.markdown("**Which pixels matter to the Forest**")
        heat(model.feature_importances_.reshape(28, 28), "hot")
    elif spec.key in ("l1", "en"):
        coef = getattr(model, "coef_", None)
        if coef is not None and np.ndim(coef) == 2:
            st.markdown(f"**Pixel weights voting for “{pred.label}”** (red = for, blue = against)")
            heat(coef[pred.label].reshape(28, 28), "coolwarm")
    elif spec.kind == "sklearn":
        st.info("No simple picture for this one: it compares your drawing with 60,000 MNIST digits.")
    else:
        try:
            from tensorflow.keras.models import Model
            shape = core.keras_input_shape(model)
            x_in = x28.reshape((1,) + shape)
            for conv in [l for l in model.layers if "conv2d" in l.name.lower()][:2]:
                st.markdown(f"**Feature maps: {conv.name}**")
                fm = np.asarray(Model(inputs=model.inputs, outputs=conv.output)([x_in], training=False))
                k, cols = fm.shape[-1], 8
                rows = -(-k // cols)
                fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.4), squeeze=False)
                for j, ax in enumerate(axes.flat):
                    if j < k:
                        ax.imshow(fm[0, :, :, j], cmap="viridis")
                    ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)
            x = x_in
            for layer in model.layers:
                x = layer(x)
                a = np.asarray(x)
                if a.ndim == 2:
                    st.caption(f"{layer.name}: {a.shape[-1]} neurons")
                    st.bar_chart(a[0])
        except Exception:  # noqa: BLE001
            st.warning("Couldn't draw this network.")


def digit_picker(key):
    st.markdown("**Which digit did you draw?**")
    if hasattr(st, "segmented_control"):
        return st.segmented_control("Which digit did you draw?", list(range(10)), selection_mode="single",
                                    default=None, key=key, label_visibility="collapsed")
    return st.radio("Which digit did you draw?", list(range(10)), index=None, horizontal=True, key=key,
                    label_visibility="collapsed")


def hero():
    st.markdown('<div class="hero"><h1>✍️ OGs vs NewGen: can you fool the machines?</h1>'
                '<p>6 old-school models (random forest, SVM…) face 7 neural networks. '
                'Draw a digit, tell us which one it is, and watch them battle.</p></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ navigation
page = st.radio("Navigate", NAV, horizontal=True, label_visibility="collapsed")

# ==================================================================
# BATTLE
# ==================================================================
if page == NAV[0]:
    hero()
    if not loaded:
        st.error("The models are unavailable right now. Please try again later.")
        st.stop()
    left, right = st.columns([5, 7])
    result = ss.result

    with left:
        canvas = st_canvas(fill_color="black", stroke_width=STROKE_WIDTH, stroke_color="white",
                           background_color="black", height=280, width=280, drawing_mode="freedraw",
                           key=f"canvas_{ss.canvas_key}", return_image_data=True)
        if result is None:
            mode = st.radio("Mode", ["😊 Normal", "😈 Fool mode"], horizontal=True, key=f"mode_{ss.canvas_key}",
                            help="Fool mode: draw a digit in a tricky or unusual style to stump the models. "
                                 "Still label it honestly!")
            label = digit_picker(f"label_{ss.canvas_key}")
            if st.button("⚔️ Battle!", type="primary", disabled=label is None):
                if canvas.image_data is None:
                    st.warning("Draw a digit first!")
                else:
                    gray28 = core.preprocess_canvas(canvas.image_data)
                    ok, msg = storage.session_gate(ss.gate, time.time())
                    if gray28.max() == 0:
                        st.warning("The pad is empty. Draw a digit first!")
                    elif not ok:
                        st.warning(msg)
                    else:
                        preds = core.predict_all(loaded, gray28)
                        m = "challenge" if mode.endswith("Fool mode") else "natural"
                        logger = safe_logger()
                        status = "offline"
                        if logger is not None:
                            row = core.build_log_row(session_id=ss.session_id, mode=m, stroke_width=STROKE_WIDTH,
                                                     label=label, gray28=gray28, preds=preds)
                            status = logger.submit(row)
                        scores = core.team_scores(preds, label)
                        total = sum(n for _, n in scores.values())
                        wrong = total - sum(c for c, _ in scores.values())
                        winner = core.round_winner(scores)
                        s = ss.stats
                        s["battles"] += 1
                        s["fooled"] += wrong
                        s["best"] = max(s["best"], wrong)
                        s["og_wins"] += winner == TEAM_OG
                        s["ng_wins"] += winner == TEAM_NG
                        ss.result = dict(gray28=gray28, preds=preds, label=int(label), mode=m, status=status,
                                         wrong=wrong, total=total, winner=winner, celebrated=False,
                                         card=core.make_share_card(gray28, label, preds, m, APP_URL))
                        st.rerun()
            st.caption("Draw one digit in any style you like, then pick which digit it is. "
                       "Battles are saved anonymously for research (details under About).")
        else:
            if st.button("✏️ Next drawing", type="primary"):
                ss.result = None
                ss.canvas_key += 1
                st.rerun()

    with right:
        if result is None:
            counters()
            st.markdown("#### How it works")
            st.markdown("1. **Draw** a digit (0-9) on the pad.\n2. **Pick** which digit you drew.\n"
                        "3. **Battle!** All 13 models read it at once; your pick stays hidden from them until they answer.")
            st.caption("The old-school team learned from raw pixels. The neural nets learned shapes. "
                       "Can a weird 7 or a footed 1 beat them?")
        else:
            preds, label = result["preds"], result["label"]
            st.markdown(f'<div class="tier">{html.escape(core.fooled_message(result["wrong"], result["total"]))}</div>',
                        unsafe_allow_html=True)
            if result["total"] and result["wrong"] / result["total"] >= 0.85 and not result["celebrated"]:
                st.balloons()
            result["celebrated"] = True
            w = result["winner"]
            st.markdown("🤝 **Draw!** Both teams scored the same." if w is None else
                        ("🏛️ **The OGs win this round!**" if w == TEAM_OG else "🚀 **NewGen wins this round!**"))
            a, b = st.columns(2)
            a.markdown(team_card(TEAM_OG, preds, label), unsafe_allow_html=True)
            b.markdown(team_card(TEAM_NG, preds, label), unsafe_allow_html=True)
            s = ss.stats
            m1, m2, m3 = st.columns(3)
            m1.metric("Your battles", s["battles"])
            m2.metric("Models you've fooled", s["fooled"])
            m3.metric("Round wins: OGs / NewGen", f"{s['og_wins']} / {s['ng_wins']}")
            msg = {"queued": "✅ Saved to the leaderboard. Thanks for contributing!",
                   "paused": "⏸️ Saving is paused for the moment (busy). Your result still counts for you.",
                   "offline": "📴 Saving is offline right now, so this battle won't be recorded."}[result["status"]]
            st.caption(msg)
            st.download_button("📸 Download share card", result["card"], file_name="ogs-vs-newgen.png", mime="image/png")
            with st.expander("🔍 Peek inside a model (slower)"):
                options = [s_.key for s_ in REGISTRY if s_.key in preds]
                pick = st.selectbox("Choose a model", options, index=None, format_func=lambda k: SPEC_BY_KEY[k].name)
                if pick:
                    inspect_model(SPEC_BY_KEY[pick], loaded[pick], result["gray28"], preds[pick])

    if is_admin():
        with st.expander("🛠️ Admin diagnostics"):
            st.write(f"Models loaded: {len(loaded)}/{len(REGISTRY)}")
            for k, msg in load_errors.items():
                st.write(f"**{SPEC_BY_KEY[k].name}**: {msg}")
            lg = safe_logger()
            st.write(lg.stats | {"pending": lg.pending()} if lg else "Logging unavailable")

# ==================================================================
# LEADERBOARD
# ==================================================================
elif page == NAV[1]:
    st.markdown("## 🏆 Leaderboard")
    df = load_board()
    if df is None or df.empty:
        st.info("No battles recorded yet. Be the first!")
    else:
        incl = st.checkbox("Include Fool-mode drawings", value=False)
        S = core.summarize(df, incl)
        if S["n"] == 0:
            st.info("No drawings match yet.")
        else:
            counters()
            r = S["rounds"]
            if r:
                st.write(f"**Rounds won:** 🏛️ OGs {r['og_wins']} · 🚀 NewGen {r['ng_wins']} · draws {r['draws']} (of {r['total']})")
            st.subheader("By family")
            fam = S["families"].copy()
            fam["avg_correct"] = fam["avg_correct"].map("{:.1%}".format)
            st.dataframe(fam.rename(columns={"avg_correct": "avg share correct"}), hide_index=True)
            st.subheader("By model (95% confidence interval)")
            m = S["models"].sort_values("accuracy", ascending=False)
            st.bar_chart(m.set_index("model")["accuracy"])
            show = m.copy()
            show["accuracy"] = show["accuracy"].map("{:.1%}".format)
            show["95% CI"] = [f"{lo:.0%} – {hi:.0%}" for lo, hi in zip(m["ci_low"], m["ci_high"])]
            st.dataframe(show[["model", "team", "family", "n", "correct", "accuracy", "95% CI"]], hide_index=True)
            st.caption("Small samples = wide intervals. Don't read much into small gaps.")

# ==================================================================
# GALLERY (moderated)
# ==================================================================
elif page == NAV[2]:
    st.markdown("## 🖼️ Gallery")
    st.caption("Only drawings that look like real digits (or that the researcher approved) are shown here.")
    tab = st.radio("View", ["🆕 Recent", "🏆 Hall of Fame: fooled almost everyone"], horizontal=True,
                   label_visibility="collapsed")
    if tab.startswith("🆕"):
        df = load_recent()
        if df is not None and not df.empty:
            t = core.n_correct_table(df)
            mod = df.get("moderation", "").astype(str).str.strip().str.lower()
            q = df.get("quality", "").astype(str).str.strip()
            auto = (mod == "") & q.isin(["", "ok"]) & (t.n_correct >= 3) & (df["mode"] == "natural")
            df = df[(mod == "approve") | auto].iloc[::-1].head(24)
            t = t.loc[df.index]
    else:
        df = load_approved()
        if df is not None and not df.empty:
            t = core.n_correct_table(df)
            df = df[(t.n_models > 0) & ((t.n_models - t.n_correct) / t.n_models.clip(lower=1) >= 0.85)].iloc[::-1]
            t = t.loc[df.index]
    if df is None or df.empty:
        st.info("Nothing to show yet.")
    else:
        cols = st.columns(4)
        for i, (idx, row) in enumerate(df.iterrows()):
            try:
                pix = core.json_to_pixels(row["pixels"])
            except Exception:  # noqa: BLE001
                continue
            with cols[i % 4]:
                st.image(np.kron(pix, np.ones((6, 6), dtype=np.uint8)), width=140, clamp=True)
                st.write(f"**Drawn as {html.escape(str(row['label']))}**")
                st.caption(f"{int(t.loc[idx, 'n_correct'])}/{int(t.loc[idx, 'n_models'])} models got it")

# ==================================================================
# ABOUT
# ==================================================================
else:
    st.markdown("## ℹ️ About this project")
    st.markdown(
        "**OGs vs NewGen** is a student research project on how well different handwriting-recognition models "
        "cope with *real* people's drawings instead of the tidy digits they were trained on.\n\n"
        "**The models:** 6 traditional machine-learning models (random forest, L1 and elastic-net logistic "
        "regression, k-nearest neighbours, SVM, gradient boosting) and 7 neural networks (5 sequential networks "
        "and 2 convolutional ones). All were trained on the classic MNIST dataset.\n\n"
        "**Why your drawings matter:** models score ~97-99% on MNIST's own test set but struggle with "
        "off-centre or unusual handwriting. Every battle adds a data point.\n\n"
        "**Privacy:** no account, no name, no personal data. We save your drawing (a 28×28 image), the digit you "
        "picked, each model's answer, and a random session ID. Please only draw digits.")
    if REPO_URL:
        st.markdown(f"[Source code]({REPO_URL})")
