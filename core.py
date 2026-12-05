"""Core logic for ICTM-Digits v2 (no Streamlit imports, so it can be tested on its own).

To add a model later (e.g. an augmented CNN): drop the file into Models_on_app/ and add
ONE ModelSpec line to REGISTRY below. The app, the team scoring and the Google-Sheet
columns all pick it up automatically.
"""
from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

APP_VERSION = "v2.1"
TEAM_OG = "OGs (Traditional)"
TEAM_NG = "NewGen (Neural Nets)"
TEAMS = [TEAM_OG, TEAM_NG]


@dataclass(frozen=True)
class ModelSpec:
    key: str        # short id; also names the sheet column "pred_<key>"
    name: str       # display name
    team: str
    family: str     # Classical ML / Sequential NN / CNN (used for reporting)
    filename: str
    kind: str       # "sklearn" or "keras"


REGISTRY = [
    # ---- OGs ----
    ModelSpec("rf",  "Random Forest",           TEAM_OG, "Classical ML", "rf_model_mnistdataset.joblib",  "sklearn"),
    ModelSpec("l1",  "L1 Lasso Model",          TEAM_OG, "Classical ML", "l1_model_mnistdataset.joblib",  "sklearn"),
    ModelSpec("en",  "Elastic Net Model",       TEAM_OG, "Classical ML", "en_model_mnistdataset.joblib",  "sklearn"),
    ModelSpec("knn", "k-Nearest Neighbours",    TEAM_OG, "Classical ML", "knn_model_mnistdataset.joblib", "sklearn"),
    ModelSpec("svm", "Support Vector Machine",  TEAM_OG, "Classical ML", "svm_model_mnistdataset.joblib", "sklearn"),
    ModelSpec("hgb", "Gradient Boosting",       TEAM_OG, "Classical ML", "hgb_model_mnistdataset.joblib", "sklearn"),
    # ---- NewGen ----
    ModelSpec("snn1", "Sequential NN 1", TEAM_NG, "Sequential NN", "L1R128_L2sig128_L3smax10.keras", "keras"),
    ModelSpec("snn2", "Sequential NN 2", TEAM_NG, "Sequential NN", "L1R264_L2sig264_L3smax10.keras", "keras"),
    ModelSpec("snn3", "Sequential NN 3", TEAM_NG, "Sequential NN", "L1R256_L2tanh128_L4R256_L4smax10.keras", "keras"),
    ModelSpec("snn4", "Sequential NN 4", TEAM_NG, "Sequential NN", "L1R10_L2sig18_L3R24_L4R6_L3smax10.keras", "keras"),
    ModelSpec("snn5", "Sequential NN 5", TEAM_NG, "Sequential NN", "L1R2_L2R4_L3sig6_L4R8_L3smax10.keras", "keras"),
    ModelSpec("cnn_shallow", "CNN (Shallow)", TEAM_NG, "CNN", "model_1_cnn.keras", "keras"),
    ModelSpec("cnn_deep",    "CNN (Deep)",    TEAM_NG, "CNN", "model_2_cnn.keras", "keras"),
]
SPEC_BY_KEY = {s.key: s for s in REGISTRY}

BASE_COLS = ["timestamp", "session_id", "app_version", "mode", "stroke_width", "label", "pixels",
             "quality", "moderation"]


# ---------------------------------------------------------------- loading
def load_models(models_dir):
    """Load every model in REGISTRY. A model that fails to load is skipped (and reported),
    so one broken file never takes the whole app down."""
    models_dir = Path(models_dir)
    loaded, errors = {}, {}
    keras_load = None
    for spec in REGISTRY:
        path = models_dir / spec.filename
        try:
            if not path.exists():
                raise FileNotFoundError(f"{spec.filename} not found in {models_dir}")
            if spec.kind == "sklearn":
                import joblib
                loaded[spec.key] = joblib.load(path)
            else:
                if keras_load is None:
                    from tensorflow.keras.models import load_model as keras_load
                loaded[spec.key] = keras_load(path, compile=False)
        except Exception as e:  # noqa: BLE001
            errors[spec.key] = f"{type(e).__name__}: {e}"
    return loaded, errors


def param_count(spec, model):
    """True weight count for Keras models (no optimizer state); None for sklearn."""
    if spec.kind == "keras":
        try:
            return int(model.count_params())
        except Exception:  # noqa: BLE001
            return None
    return None


# ---------------------------------------------------------------- preprocessing
def preprocess_canvas(rgba):
    """Canvas RGBA (280x280x4) -> uint8 28x28. Identical to the v1 pipeline."""
    import cv2
    gray = cv2.cvtColor(np.asarray(rgba, dtype=np.uint8), cv2.COLOR_RGBA2GRAY)
    return cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- prediction
@dataclass
class Prediction:
    label: int
    confidence: float | None = None


def keras_input_shape(model):
    try:
        return tuple(model.input_shape[1:])
    except Exception:  # noqa: BLE001
        return tuple(model.inputs[0].shape[1:])


def predict_one(spec, model, gray28):
    x28 = np.asarray(gray28, dtype=np.float32) / 255.0
    if spec.kind == "sklearn":
        x = x28.reshape(1, 784)
        label = int(model.predict(x)[0])
        conf = None
        try:
            conf = float(np.max(model.predict_proba(x)[0]))
        except Exception:  # noqa: BLE001  (e.g. SVM without probabilities)
            pass
        return Prediction(label, conf)
    shape = keras_input_shape(model)              # (28, 28) or (28, 28, 1)
    out = model(x28.reshape((1,) + shape), training=False)
    probs = np.asarray(out)[0]
    label = int(np.argmax(probs))
    return Prediction(label, float(probs[label]))


def predict_all(loaded, gray28):
    preds = {}
    for spec in REGISTRY:
        if spec.key in loaded:
            try:
                preds[spec.key] = predict_one(spec, loaded[spec.key], gray28)
            except Exception:  # noqa: BLE001
                pass
    return preds


# ---------------------------------------------------------------- scoring
def team_scores(preds, label):
    """-> {team: (n_correct, n_models)} using only the models that produced a prediction."""
    out = {}
    for team in TEAMS:
        keys = [s.key for s in REGISTRY if s.team == team and s.key in preds]
        correct = sum(int(preds[k].label == int(label)) for k in keys)
        out[team] = (correct, len(keys))
    return out


def round_winner(scores):
    """Winner by FRACTION correct (teams have different sizes). Returns team name or None for a draw."""
    fr = {t: (c / n if n else None) for t, (c, n) in scores.items()}
    a, b = fr[TEAM_OG], fr[TEAM_NG]
    if a is None or b is None or math.isclose(a, b):
        return None
    return TEAM_OG if a > b else TEAM_NG


# ---------------------------------------------------------------- logging helpers
def pixels_to_json(gray28):
    return json.dumps(np.asarray(gray28, dtype=np.uint8).reshape(-1).tolist(), separators=(",", ":"))


def json_to_pixels(s):
    return np.array(json.loads(s), dtype=np.uint8).reshape(28, 28)


def quality_flags(gray28):
    """Cheap automatic flags. Drawings are NEVER rejected for these: they are only labelled, so
    they can be filtered out of the gallery and the analysis. Thresholds come from the 146 v1 drawings."""
    a = np.asarray(gray28, dtype=np.float32) / 255.0
    ink = float(a.sum())
    flags = []
    rows, cols = np.where(a > 0.1)
    if len(rows):
        h, w = int(rows.max() - rows.min() + 1), int(cols.max() - cols.min() + 1)
    else:
        h = w = 0
    if ink < 20 or (h <= 10 and w <= 10):
        flags.append("tiny")
    if ink > 150:
        flags.append("scribble")
    if w >= 20 and w >= 1.15 * h:
        flags.append("wide")
    return flags


def n_correct_table(df):
    """Per-row number of correct models / models present, from a v2 sheet DataFrame."""
    import pandas as pd
    label = pd.to_numeric(df.get("label"), errors="coerce")
    correct = pd.Series(0, index=df.index, dtype=int)
    present = pd.Series(0, index=df.index, dtype=int)
    for spec in REGISTRY:
        col = f"pred_{spec.key}"
        if col in df.columns:
            pred = pd.to_numeric(df[col], errors="coerce")
            present += pred.notna().astype(int)
            correct += ((pred == label) & pred.notna()).astype(int)
    return pd.DataFrame({"n_correct": correct, "n_models": present})


def fooled_message(wrong, total):
    if total == 0:
        return ""
    r = wrong / total
    if wrong == 0:
        return f"Nobody blinked: all {total} models read it correctly."
    if wrong == total:
        return f"TOTAL KO! You fooled all {total} models."
    if r < 0.34:
        return f"A few stumbled: {wrong} of {total} models were fooled."
    if r < 0.67:
        return f"You split the room: {wrong} of {total} models were fooled."
    return f"Stumper! {wrong} of {total} models were fooled."


def build_log_row(*, session_id, mode, stroke_width, label, gray28, preds, now=None):
    now = now or datetime.datetime.now()
    row = {
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "session_id": session_id,
        "app_version": APP_VERSION,
        "mode": mode,
        "stroke_width": stroke_width,
        "label": int(label),
        "pixels": pixels_to_json(gray28),
        "quality": "|".join(quality_flags(gray28)) or "ok",
        "moderation": "",
    }
    for spec in REGISTRY:
        if spec.key in preds:
            row[f"pred_{spec.key}"] = int(preds[spec.key].label)
    return row


def canonical_header():
    return BASE_COLS + [f"pred_{s.key}" for s in REGISTRY]


def align_row(header, row):
    """Keep the sheet's existing column order; append any new columns at the end.
    Returns (new_header, list_of_cell_values)."""
    header = list(header) if header else canonical_header()
    for col in row:
        if col not in header:
            header.append(col)
    return header, [row.get(h, "") for h in header]


# ---------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def summarize(df, include_challenge=False):
    """df = the v2 sheet as a DataFrame of strings. Returns per-model, per-team, per-family stats."""
    import pandas as pd

    d = df.copy()
    if not include_challenge and "mode" in d.columns:
        d = d[d["mode"].astype(str).str.strip() != "challenge"]
    d["label"] = pd.to_numeric(d.get("label"), errors="coerce")
    d = d.dropna(subset=["label"])
    n_rows = len(d)
    empty = dict(n=n_rows, models=pd.DataFrame(), teams=pd.DataFrame(), families=pd.DataFrame(), rounds={})
    if n_rows == 0:
        return empty

    label = d["label"].astype(int)
    ok, rows = {}, []
    for spec in REGISTRY:
        col = f"pred_{spec.key}"
        if col not in d.columns:
            continue
        pred = pd.to_numeric(d[col], errors="coerce")
        mask = pred.notna()
        if not mask.any():
            continue
        correct = pred[mask].astype(int) == label[mask]
        ok[spec.key] = correct.reindex(d.index).astype(float)  # NaN where model had no prediction
        k, n = int(correct.sum()), int(mask.sum())
        lo, hi = wilson(k, n)
        rows.append(dict(model=spec.name, team=spec.team, family=spec.family,
                         n=n, correct=k, accuracy=k / n, ci_low=lo, ci_high=hi))
    if not ok:
        return empty
    okdf = pd.DataFrame(ok)

    def group_frac(keys):
        cols = [k for k in keys if k in okdf.columns]
        return okdf[cols].mean(axis=1, skipna=True) if cols else None

    team_frac = {t: group_frac([s.key for s in REGISTRY if s.team == t]) for t in TEAMS}
    team_rows = []
    for t, fr in team_frac.items():
        if fr is not None and fr.notna().any():
            team_rows.append(dict(team=t, avg_correct=float(fr.mean()), rounds=int(fr.notna().sum())))
    fam_rows = []
    for fam in dict.fromkeys(s.family for s in REGISTRY):
        fr = group_frac([s.key for s in REGISTRY if s.family == fam])
        if fr is not None and fr.notna().any():
            fam_rows.append(dict(family=fam, avg_correct=float(fr.mean()), rounds=int(fr.notna().sum())))

    rounds = {}
    a, b = team_frac[TEAM_OG], team_frac[TEAM_NG]
    if a is not None and b is not None:
        both = a.notna() & b.notna()
        diff = (a[both] - b[both]).round(9)
        rounds = dict(og_wins=int((diff > 0).sum()), ng_wins=int((diff < 0).sum()),
                      draws=int((diff == 0).sum()), total=int(both.sum()))
    return dict(n=n_rows, models=pd.DataFrame(rows), teams=pd.DataFrame(team_rows),
                families=pd.DataFrame(fam_rows), rounds=rounds)


# ---------------------------------------------------------------- share card
def make_share_card(gray28, label, preds, mode, app_url=""):
    """1200x675 PNG (bytes) summarising one battle, for sharing. Built server-side from our own data only."""
    import io
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont

    def font(size, bold=False):
        try:
            name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
            return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)
        except Exception:  # noqa: BLE001
            return ImageFont.load_default()

    W, H = 1200, 675
    img = Image.new("RGB", (W, H), (17, 17, 27))
    d = ImageDraw.Draw(img)
    scores = team_scores(preds, label)
    total = sum(n for _, n in scores.values())
    wrong = total - sum(c for c, _ in scores.values())

    # drawing
    px = Image.fromarray(np.asarray(gray28, dtype=np.uint8)).resize((420, 420), Image.NEAREST)
    d.rectangle((52, 112, 52 + 428, 112 + 428), outline=(230, 230, 240), width=4)
    img.paste(px.convert("RGB"), (56, 116))
    d.text((56, 560), f"I drew a {int(label)}", font=font(40, True), fill=(240, 240, 250))

    # text + bars
    x0 = 560
    d.text((x0, 50), "OGs vs NewGen", font=font(60, True), fill=(250, 250, 255))
    headline = (f"I fooled {wrong} of {total} models!" if mode == "challenge" or wrong > 0
                else f"All {total} models got it right")
    d.text((x0, 140), headline, font=font(40, True), fill=(255, 214, 102))
    colours = {TEAM_OG: (217, 119, 6), TEAM_NG: (124, 58, 237)}
    y = 250
    for team in TEAMS:
        c, n = scores[team]
        d.text((x0, y), f"{team}", font=font(32, True), fill=(235, 235, 245))
        d.text((x0 + 520, y), f"{c}/{n}", font=font(32, True), fill=(235, 235, 245))
        d.rounded_rectangle((x0, y + 52, x0 + 580, y + 86), radius=12, fill=(45, 45, 62))
        if n and c:
            d.rounded_rectangle((x0, y + 52, x0 + max(24, int(580 * c / n)), y + 86), radius=12, fill=colours[team])
        y += 135
    d.text((x0, 540), "Can you fool the machines?", font=font(30), fill=(190, 190, 210))
    if app_url:
        d.text((x0, 590), app_url.replace("https://", ""), font=font(28, True), fill=(160, 200, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
