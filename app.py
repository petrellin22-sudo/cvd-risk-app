"""app.py - CVD Risk Assessment Platform (Streamlit front end).
Run locally:  streamlit run app.py"""
import time
import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import engine as E
from report import build_pdf

st.set_page_config(page_title="CVD Risk Assessment Platform", page_icon="🫀", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
h1 {color:#1F2A44; font-weight:700;}
[data-testid="stFileUploaderDropzone"] {border: 2px dashed #7A8BA8; border-radius: 14px;
    background: #F4F6FA; padding: 2.2rem 1rem;}
[data-testid="stFileUploaderDropzone"]:hover {border-color:#1F2A44; background:#EEF1F7;}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
    background:#C62828; border:none; font-size:1.05rem; font-weight:600; padding:0.7rem 1.2rem; border-radius:10px;}
.steps {display:flex; gap:10px; margin: 0.4rem 0 1.2rem 0;}
.step {flex:1; text-align:center; padding:10px; border-radius:10px; background:#EEF1F7; color:#7A8BA8;
       font-weight:600; font-size:0.9rem; border:1px solid #DDE2EC;}
.step.on {background:#1F2A44; color:white; border-color:#1F2A44;}
.step.done {background:#E7F3EA; color:#2E7D32; border-color:#BFDDC6;}
.verdict {padding:16px 20px; border-radius:12px; color:white; margin:0.5rem 0 1rem 0;}
.verdict h3 {margin:0; color:white;}
</style>
""", unsafe_allow_html=True)

COLORS = {"stable": "#2E7D32", "drift": "#E08E0B", "decay": "#C62828", "both": "#8E1B1B"}


@st.cache_resource(show_spinner="Training baseline model...")
def load_baseline():
    return E.Baseline(os.path.join(HERE, "data", "heart_disease_baseline.csv"))


def stepper(stage):
    names = ["1 · Uploading", "2 · Processing", "3 · Drift Analysis", "4 · Report Ready"]
    html = '<div class="steps">'
    for i, n in enumerate(names):
        cls = "done" if i < stage else "on" if i == stage else ""
        html += f'<div class="step {cls}">{"✓ " if i < stage else ""}{n}</div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


bl = load_baseline()

st.title("🫀 CVD Risk Assessment Platform")
st.caption("Upload patient risk data → logistic regression scoring → drift 'Legit Check' → auto-generated PDF report")

with st.sidebar:
    st.subheader("Baseline model")
    st.write(f"Logistic regression trained on **{len(bl.train):,}** patients from the original Heart Disease file.")
    st.metric("Holdout AUC", f"{bl.auc:.3f}")
    st.metric("Baseline 10-yr CHD rate", f"{bl.event_rate:.1%}")
    st.divider()
    st.subheader("Sample test files")
    st.caption("Download one and drop it in the upload zone.")
    sd = os.path.join(HERE, "sample_data")
    for f in sorted(os.listdir(sd)):
        with open(os.path.join(sd, f), "rb") as fh:
            st.download_button(f, fh.read(), file_name=f, mime="text/csv", key=f, width="stretch")

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.pdf = None
    st.session_state.fname = None

up = st.file_uploader("Drag and drop your **Risk Data** CSV here", type=["csv", "xlsx"],
                      help="Columns like the Heart Disease file (age, sysBP, glucose, ... and TenYearCHD/TenYearCVD if known). "
                           "Extra columns and missing values are handled automatically.")

# reset if a new file is dropped in
if up is not None and up.name != st.session_state.fname:
    st.session_state.result, st.session_state.pdf, st.session_state.fname = None, None, up.name

stage_box = st.empty()
if up is None:
    with stage_box.container():
        stepper(-1)
    st.info("Waiting for a file. Use the sample files in the sidebar if you need test data.")
    st.stop()

if st.session_state.result is None:
    with stage_box.container():
        stepper(0)
    try:
        preview = E.read_any(up.getvalue(), up.name)
        st.success(f"Uploaded **{up.name}** — {len(preview):,} rows, {preview.shape[1]} columns.")
        with st.expander("Preview raw data"):
            st.dataframe(preview.head(20), width="stretch")
    except Exception as e:
        st.error(f"Couldn't read this file: {e}")
        st.stop()

run = st.button("Analyze & Generate Report", type="primary", width="stretch")

if run:
    with stage_box.container():
        stepper(1)
    with st.status("Processing...", expanded=True) as status:
        try:
            st.write("🧹 Cleaning data (missing values, extra columns, bad entries)...")
            time.sleep(0.3)
            st.write("📈 Scoring patients with the logistic regression model...")
            res = E.run_pipeline(bl, up.getvalue(), up.name)
            st.write("🔍 Running drift detection & Legit Check...")
            time.sleep(0.3)
            st.write("📄 Rendering PDF report...")
            pdf = build_pdf(res, bl)
            st.session_state.result, st.session_state.pdf = res, pdf
            status.update(label="Analysis complete — Report Ready", state="complete", expanded=False)
        except Exception as e:
            status.update(label="Pipeline failed", state="error")
            st.error(f"Something went wrong: {e}")
            st.stop()

res = st.session_state.result
if res is None:
    st.stop()

with stage_box.container():
    stepper(4)

v, perf, drift, clean = res["verdict"], res["perf"], res["drift"], res["clean"]
st.markdown(f'<div class="verdict" style="background:{COLORS[v["code"]]}"><h3>Legitimacy Verdict: {v["verdict"]}</h3>'
            f'{v["action"]}</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients scored", f"{len(clean):,}", f"{res['summary']['rows_in'] - len(clean)} rows removed", delta_color="off")
c2.metric("Avg predicted risk", f"{clean.risk_score.mean():.1%}", f"{clean.risk_score.mean() - bl.event_rate:+.1%} vs baseline", delta_color="inverse")
c3.metric("Drifted features", f"{v['n_major'] + v['n_moderate']} of {len(drift)}", f"{v['n_major']} major, {v['n_moderate']} moderate", delta_color="off")
if perf.get("testable"):
    c4.metric("AUC (old model)", f"{perf['auc_new']:.3f}", f"{-perf['auc_drop']:+.3f} vs baseline")
else:
    c4.metric("AUC (old model)", "n/a", "no outcome column", delta_color="off")

tab1, tab2, tab3, tab4 = st.tabs(["Drift analysis", "Risk factors", "Model check", "Cleaning log"])

with tab1:
    d = drift.sort_values("psi")
    fig = go.Figure(go.Bar(x=d.psi, y=d.label, orientation="h",
                           marker_color=["#C62828" if l == "Major" else "#E08E0B" if l == "Moderate" else "#7A8BA8" for l in d.level],
                           hovertemplate="%{y}: PSI %{x:.3f}<extra></extra>"))
    fig.add_vline(E.PSI_MODERATE, line_dash="dash", line_color="#E08E0B", annotation_text="moderate")
    fig.add_vline(E.PSI_MAJOR, line_dash="dash", line_color="#C62828", annotation_text="major")
    fig.update_layout(title="Population Stability Index by feature (new file vs baseline)", height=430,
                      margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="white", xaxis_title="PSI")
    st.plotly_chart(fig, width="stretch")

    feat = st.selectbox("Compare a feature's distribution", list(drift.feature),
                        format_func=lambda f: E.LABELS[f])
    fig2 = go.Figure()
    fig2.add_histogram(x=bl.train_clean[feat], histnorm="probability", name="Baseline", marker_color="#7A8BA8", opacity=0.6)
    fig2.add_histogram(x=clean[feat], histnorm="probability", name="Uploaded file", marker_color="#C62828", opacity=0.6)
    fig2.update_layout(barmode="overlay", height=320, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white")
    st.plotly_chart(fig2, width="stretch")
    tbl = drift.drop(columns="feature").rename(columns={"label": "Feature", "baseline_mean": "Baseline mean",
                                                        "new_mean": "File mean", "psi": "PSI", "ks_p": "KS p-value", "level": "Status"})
    st.dataframe(tbl.style.format({"Baseline mean": "{:.2f}", "File mean": "{:.2f}", "PSI": "{:.3f}", "KS p-value": "{:.3g}"}, na_rep="-"),
                 width="stretch", hide_index=True)

with tab2:
    st.caption(f"Top significant risk factors (from the {res['top_source']}) with recommended interventions")
    for i, r in enumerate(res["top"].itertuples(), 1):
        st.markdown(f"**{i}. {r.label}** — odds ratio {r.or_scaled:.2f} ({r.unit}), p = {r.p:.2g}  \n{r.intervention}")
    fig3 = go.Figure()
    fig3.add_histogram(x=bl.predict(bl.train_clean), histnorm="probability", name="Baseline", marker_color="#7A8BA8", opacity=0.6)
    fig3.add_histogram(x=clean.risk_score, histnorm="probability", name="Uploaded file", marker_color="#C62828", opacity=0.6)
    fig3.update_layout(barmode="overlay", title="Predicted 10-year CHD risk", height=320, plot_bgcolor="white",
                       margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig3, width="stretch")

with tab3:
    for r in v["reasons"]:
        st.write("• " + r)
    ct = bl.coef_table().rename(index=E.LABELS)
    st.dataframe(ct.style.format({"coef": "{:.4f}", "p": "{:.4f}", "OR": "{:.3f}"}), width="stretch")

with tab4:
    for line in res["log"]:
        st.write("• " + line)

st.divider()
st.download_button("⬇ Generate Report (PDF)", st.session_state.pdf, type="primary", width="stretch",
                   file_name=f"CVD_Risk_Report_{res['file'].rsplit('.', 1)[0]}.pdf", mime="application/pdf")
