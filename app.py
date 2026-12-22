import time
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

from common import features, report, score
from explain import lime_explain, names, shap_explain

st.set_page_config("NetGuard", "🛡️", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 15% 0%, #18284a 0%, #0b1220 60%); color: #e6edf7;}
.stApp p, .stApp label, .stApp h2, .stApp h3 {color: #e6edf7;}
h1 {background: linear-gradient(90deg, #7cc4ff, #b69cff); -webkit-background-clip: text;
    -webkit-text-fill-color: transparent; filter: drop-shadow(0 8px 14px rgba(124,196,255,.3));}
[data-testid="stMetric"], [data-testid="stVegaLiteChart"], [data-testid="stDataFrame"] {
    background: linear-gradient(145deg, #1d2b48, #111a2c); border: 1px solid rgba(255,255,255,.09);
    border-radius: 16px; padding: 16px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,.1), 0 10px 20px rgba(0,0,0,.45), 0 26px 50px rgba(0,0,0,.35);
    transform: perspective(900px); transition: transform .25s ease, box-shadow .25s ease;}
[data-testid="stMetric"]:hover {
    transform: perspective(900px) rotateX(6deg) translateY(-8px);
    box-shadow: inset 0 1px 0 rgba(255,255,255,.15), 0 18px 30px rgba(0,0,0,.5), 0 40px 70px rgba(74,163,255,.18);}
[data-testid="stVegaLiteChart"]:hover {transform: perspective(900px) rotateX(2deg) translateY(-5px);}
section[data-testid="stSidebar"] {background: #0d1526; box-shadow: 10px 0 30px rgba(0,0,0,.55);}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return keras.models.load_model("autoencoder.keras"), joblib.load("artifacts.joblib")


@st.cache_data(show_spinner="Scoring flows...")
def run(df):
    model, art = load_model()
    X = art["prep"].transform(features(df)).astype("float32")
    start = time.perf_counter()
    err = score(model, X)
    return X, err, (time.perf_counter() - start) / len(df) * 1000


def get_db():
    """One Supabase client per browser session; None when secrets are not configured."""
    try:
        cfg = st.secrets["supabase"]
    except Exception:
        return None
    if "db" not in st.session_state:
        from supabase import create_client
        st.session_state.db = create_client(cfg["url"], cfg["key"])
    return st.session_state.db


def login_page(db):
    st.title("🛡️ NetGuard")
    log_in, sign_up = st.tabs(["Log in", "Sign up"])
    with log_in:
        email = st.text_input("Email", key="li_email")
        password = st.text_input("Password", type="password", key="li_pw")
        if st.button("Log in"):
            try:
                st.session_state.user = db.auth.sign_in_with_password(
                    {"email": email, "password": password}).user.email
                st.rerun()
            except Exception:
                st.error("Wrong email or password.")
    with sign_up:
        email = st.text_input("Email", key="su_email")
        password = st.text_input("Password (min 6 characters)", type="password", key="su_pw")
        if st.button("Create account"):
            try:
                res = db.auth.sign_up({"email": email, "password": password})
                if res.session:
                    st.session_state.user = res.user.email
                    st.rerun()
                st.success("Account created. Check your email to confirm, then log in.")
            except Exception as e:
                st.error(f"Could not sign up: {e}")
    st.caption("File names and result counts of uploads are logged. File contents are never stored.")


def bars(series, color):
    d = series.rename("value").rename_axis("feature").reset_index()
    return alt.Chart(d).mark_bar(color=color).encode(
        x="value:Q", y=alt.Y("feature:N", sort="-x", title=None), tooltip=["feature", "value"])


def top(series, n=8):
    return series.reindex(series.abs().nlargest(n).index)


model, art = load_model()
tau = art["threshold"]

db = get_db()
user = st.session_state.get("user")
if db and not user:
    login_page(db)
    st.stop()
is_admin = bool(db) and user == st.secrets["supabase"].get("admin_email")

with st.sidebar:
    st.title("🛡️ NetGuard")
    st.caption("Self-Supervised IDS")
    if db:
        st.caption(f"Logged in as {user}")
        if st.button("Log out"):
            db.auth.sign_out()
            st.session_state.clear()
            st.rerun()
    admin_view = is_admin and st.radio("View", ["Dashboard", "Admin: upload log"]) != "Dashboard"
    file = st.file_uploader("Upload traffic CSV (UNSW-NB15 columns)", type="csv")
    mult = st.slider("Anomaly threshold (× τ)", 0.5, 3.0, 1.0, 0.05)
    top_k = st.selectbox("Top-K alerts to explain", [5, 10, 20], index=1)
    explain_on = st.toggle("Run SHAP & LIME")
    st.caption(f"Base τ = {tau:.4f} (95th percentile of normal validation error)")
    st.success("Model: Autoencoder (self-supervised)")

if admin_view:
    st.title("Upload log")
    log = pd.DataFrame(db.table("uploads").select("*").order("created_at", desc=True).limit(500).execute().data)
    if log.empty:
        st.info("No uploads yet.")
    else:
        a, b = st.columns(2)
        a.metric("Total uploads", len(log))
        b.metric("Unique users", log.user_email.nunique())
        st.dataframe(log, width="stretch", hide_index=True)
    st.stop()

if file:
    try:
        df = pd.read_csv(file)
    except Exception:
        st.error("Could not read this file. Please upload a CSV.")
        st.stop()
elif Path("sample.csv").exists():
    df = pd.read_csv("sample.csv")
    st.info("Showing the bundled 500-flow sample. Upload a CSV in the sidebar to analyse your own.")
else:
    st.stop()

missing = sorted(set(art["prep"].feature_names_in_) - set(df.columns))
if missing:
    st.error("This does not look like a UNSW-NB15 CSV. Missing columns: "
             + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))
    st.stop()

X, err, ms = run(df)
thr = tau * mult
flag, high = err > thr, err > 3 * thr

if db and file and (file.name, file.size) not in st.session_state.setdefault("logged", set()):
    st.session_state.logged.add((file.name, file.size))
    try:
        db.table("uploads").insert({"user_email": user, "file_name": file.name,
                                    "rows": len(df), "anomalies": int(flag.sum())}).execute()
    except Exception:
        st.warning("Could not write the upload log.")

st.title("Self-Supervised Anomaly Detection in Network Traffic")
k = st.columns(4)
k[0].metric("Total flows analysed", f"{len(df):,}")
k[1].metric("Anomalies flagged", f"{flag.sum():,}", f"{flag.mean():.1%} of traffic", delta_color="off")
k[2].metric("High-risk alerts", f"{high.sum():,}", "error > 3 × threshold", delta_color="off")
k[3].metric("Avg inference time", f"{ms:.3f} ms/flow")

if "label" in df:
    st.subheader("Model performance on this file")
    try:
        r = report(df["label"], flag.astype(int), err)
        cols = st.columns(6)
        for col, (name, key) in zip(cols, [("Accuracy", "accuracy"), ("Precision", "precision"),
                                           ("Recall", "recall"), ("F1", "f1"),
                                           ("False alarm rate", "false_alarm_rate"), ("ROC-AUC", "roc_auc")]):
            col.metric(name, f"{r[key]:.3f}" if key == "roc_auc" else f"{r[key]:.2%}")
    except ValueError:
        st.warning("Performance needs both normal and attack rows in the file.")

st.subheader("Anomaly timeline")
t = pd.DataFrame({"flow": np.arange(len(err)), "error": err})
t = t.loc[t.groupby(t.flow // max(1, len(t) // 1500)).error.idxmax()]
line = alt.Chart(t).mark_line(color="#4aa3ff").encode(
    x=alt.X("flow:Q", title="Flow index (row order)"), y=alt.Y("error:Q", title="Reconstruction error"))
rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color="#ff5c5c", strokeDash=[6, 4]).encode(y="y:Q")
st.altair_chart(line + rule, width="stretch")

st.subheader("Alert triage queue")
alerts = df.assign(error=err)[flag].sort_values("error", ascending=False)
if alerts.empty:
    st.success("No anomalies at this threshold.")
    st.stop()
alerts.insert(0, "risk", np.where(high[alerts.index], "HIGH", "MEDIUM"))
show = ["risk"] + [c for c in ["id", "proto", "service", "state"] if c in alerts] + ["error"]
st.dataframe(alerts[show].head(100), width="stretch", hide_index=True)

st.subheader("Explainable AI deep-dive")
pick = st.selectbox("Flow to explain", alerts.index[:top_k],
                    format_func=lambda i: f"Flow {df['id'][i] if 'id' in df else i} · error {err[i]:.3f}")
x = X[[pick]]
fn = names(art["prep"])
bg = art["background"]
base = np.mean((bg - model.predict(bg, verbose=0)) ** 2, axis=0)
per = (x[0] - model.predict(x, verbose=0)[0]) ** 2
ratio = pd.Series(per / (base + 1e-8), index=fn).nlargest(8)

c1, c2, c3 = st.columns(3)
if explain_on:
    with st.spinner("Computing SHAP and LIME..."):
        shap_s = top(pd.Series(shap_explain(model, art, x)))
        lime_s = top(pd.Series(lime_explain(model, art, x)))
    overlap = len(set(shap_s.abs().nlargest(5).index) & set(lime_s.abs().nlargest(5).index))
    st.caption(f"SHAP vs LIME agreement: {overlap}/5 of the top features match")
    c1.markdown("**SHAP attribution**")
    c1.altair_chart(bars(shap_s, "#ff6b6b"), width="stretch")
    c2.markdown("**LIME local explanation**")
    c2.altair_chart(bars(lime_s, "#ffb347"), width="stretch")
else:
    c1.info("Turn on **Run SHAP & LIME** in the sidebar.")
c3.markdown("**Per-feature reconstruction error (× normal baseline)**")
c3.altair_chart(bars(ratio.round(1), "#4aa3ff"), width="stretch")