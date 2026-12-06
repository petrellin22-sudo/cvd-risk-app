"""report.py - builds the stakeholder PDF on the fly with ReportLab. Nothing is hand-written:
every number, table and sentence comes from the pipeline result."""
import io
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether)
import engine as E

NAVY = colors.HexColor("#1F2A44")
VERDICT_COLORS = {"stable": "#2E7D32", "drift": "#E08E0B", "decay": "#C62828", "both": "#8E1B1B"}

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=18, textColor=NAVY, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=NAVY, spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
CELL = ParagraphStyle("c", parent=BODY, fontSize=8.5, leading=11)


def _table(data, widths, header_bg=NAVY, zebra=True):
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), header_bg), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
             ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
             ("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(1, len(data)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F4F6FA")))
    t.setStyle(TableStyle(style))
    return t


def _psi_chart(drift):
    d = drift.sort_values("psi")
    col = ["#C62828" if l == "Major" else "#E08E0B" if l == "Moderate" else "#7A8BA8" for l in d.level]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.barh(d.label, d.psi, color=col)
    ax.axvline(E.PSI_MODERATE, ls="--", lw=0.8, color="#E08E0B")
    ax.axvline(E.PSI_MAJOR, ls="--", lw=0.8, color="#C62828")
    ax.set_xlabel("Population Stability Index (PSI) vs. baseline")
    ax.text(E.PSI_MODERATE, len(d) - 0.4, " moderate", fontsize=7, color="#E08E0B")
    ax.text(E.PSI_MAJOR, len(d) - 0.4, " major", fontsize=7, color="#C62828")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    return Image(buf, width=6.6 * inch, height=3.0 * inch)


def _risk_hist(clean, base_scores):
    fig, ax = plt.subplots(figsize=(7, 2.4), dpi=150)
    bins = np.linspace(0, max(0.8, clean.risk_score.max()), 30)
    ax.hist(base_scores, bins=bins, density=True, alpha=0.45, color="#7A8BA8", label="Baseline")
    ax.hist(clean.risk_score, bins=bins, density=True, alpha=0.6, color="#C62828", label="Uploaded file")
    ax.set_xlabel("Predicted 10-year CHD risk"); ax.set_yticks([])
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=8); fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    return Image(buf, width=6.6 * inch, height=2.25 * inch)


def build_pdf(res: dict, bl) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=0.7 * inch, rightMargin=0.7 * inch,
                            topMargin=0.6 * inch, bottomMargin=0.6 * inch,
                            title="CVD Risk Assessment Report")
    v, perf, clean, drift = res["verdict"], res["perf"], res["clean"], res["drift"]
    s = []

    s.append(Paragraph("CVD Risk Assessment Report", H1))
    s.append(Paragraph(f"File: <b>{res['file']}</b> &nbsp;|&nbsp; Generated {datetime.now():%b %d, %Y %I:%M %p} "
                       f"&nbsp;|&nbsp; {len(clean)} patients scored", SMALL))
    s.append(Spacer(1, 8))

    # verdict banner
    vc = colors.HexColor(VERDICT_COLORS[v["code"]])
    banner = Table([[Paragraph(f"<font color='white'><b>LEGITIMACY VERDICT: {v['verdict']}</b></font>",
                               ParagraphStyle("v", parent=BODY, fontSize=13, leading=16))],
                    [Paragraph(f"<font color='white'>{v['action']}</font>", BODY)]], colWidths=[7.1 * inch])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), vc), ("LEFTPADDING", (0, 0), (-1, -1), 10),
                                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    s.append(banner)

    # ---------------- CLINICAL VIEW
    s.append(Paragraph("Clinical View", H2))
    hi = (clean.risk_score >= 0.20).mean()
    base_hi = (bl.predict(bl.train_clean) >= 0.20).mean()
    s.append(Paragraph(
        f"Average predicted 10-year coronary heart disease risk in this file is <b>{clean.risk_score.mean():.1%}</b> "
        f"(baseline {bl.event_rate:.1%}). <b>{hi:.0%}</b> of patients are high risk (20% or more), "
        f"compared with {base_hi:.0%} in the baseline population.", BODY))
    s.append(Spacer(1, 4))
    top = res["top"]
    if len(top):
        rows = [["#", "Risk factor", "Odds ratio", "File avg (base)", "Recommended intervention"]]
        for i, r in enumerate(top.itertuples(), 1):
            unit = "yes vs no" if r.feature in E.BINARY else r.unit
            avg = f"{r.new_mean:.0%} ({r.base_mean:.0%})" if r.feature in E.BINARY else f"{r.new_mean:.1f} ({r.base_mean:.1f})"
            rows.append([str(i), Paragraph(f"<b>{r.label}</b>", CELL),
                         Paragraph(f"{r.or_scaled:.2f}<br/><font size=7>{unit}</font>", CELL),
                         avg, Paragraph(r.intervention, CELL)])
        s.append(_table(rows, [0.3 * inch, 1.2 * inch, 0.9 * inch, 1.3 * inch, 3.4 * inch]))
        s.append(Paragraph(f"Top {len(top)} statistically significant (p &lt; 0.05) factors ranked by standardized effect, "
                           f"from the {res['top_source']}.", SMALL))
    else:
        s.append(Paragraph("No risk factor was statistically significant in this file.", BODY))
    s.append(Spacer(1, 4))
    s.append(_risk_hist(clean, bl.predict(bl.train_clean)))

    # ---------------- TECHNICAL VIEW
    s.append(PageBreak())
    s.append(Paragraph("Technical View", H2))
    s.append(Paragraph("<b>1. Legitimacy check (logic gate)</b>", BODY))
    for r in v["reasons"]:
        s.append(Paragraph("&bull; " + r, BODY))
    s.append(Paragraph(
        f"Rules: Data Drift = any feature PSI &ge; {E.PSI_MAJOR} or 3+ features PSI &ge; {E.PSI_MODERATE}. "
        f"Model Decay = (AUC drop &ge; {E.AUC_DROP} or |observed - predicted rate| &ge; {E.CALIB_GAP:.0%}) AND the "
        f"likelihood-ratio test says the old weights don't fit (p &lt; {E.LR_ALPHA}). "
        "If performance drops but the weights still fit, the drop is blamed on the population change (Data Drift).", SMALL))
    if not perf.get("testable"):
        s.append(Paragraph(f"Model decay not tested: {perf.get('reason')}", BODY))
    else:
        s.append(Spacer(1, 4))
        pr = [["Metric", "Baseline holdout", "Uploaded file"],
              ["ROC AUC (old model)", f"{perf['auc_baseline']:.3f}", f"{perf['auc_new']:.3f}"],
              ["Brier score", f"{perf['brier_baseline']:.3f}", f"{perf['brier_new']:.3f}"],
              ["Observed CHD rate", f"{bl.holdout_clean[E.TARGET].mean():.1%}", f"{perf['obs_rate']:.1%}"],
              ["Mean predicted risk", f"{bl.predict(bl.holdout_clean).mean():.1%}", f"{perf['pred_rate']:.1%}"],
              ["AUC if refit on this file", "-", f"{perf['auc_refit']:.3f}"],
              ["LR test (old vs refit weights)", "-", f"chi2={perf['lr_stat']:.1f}, p={perf['lr_p']:.2g}"]]
        s.append(_table(pr, [2.6 * inch, 2.0 * inch, 2.5 * inch]))

    s.append(Paragraph("<b>2. Drift analysis</b>", BODY))
    s.append(_psi_chart(drift))
    dr = [["Feature", "Baseline mean", "File mean", "PSI", "KS p-value", "Status"]]
    for r in drift.itertuples():
        dr.append([r.label, f"{r.baseline_mean:.2f}", f"{r.new_mean:.2f}", f"{r.psi:.3f}",
                   "-" if np.isnan(r.ks_p) else f"{r.ks_p:.3g}", r.level])
    t = _table(dr, [1.6 * inch, 1.1 * inch, 1.1 * inch, 0.8 * inch, 1.1 * inch, 1.0 * inch])
    for i, r in enumerate(drift.itertuples(), 1):
        if r.level != "Stable":
            t.setStyle(TableStyle([("TEXTCOLOR", (5, i), (5, i), colors.HexColor("#C62828" if r.level == "Major" else "#B26A00")),
                                   ("FONTNAME", (5, i), (5, i), "Helvetica-Bold")]))
    s.append(t)

    s.append(Paragraph("<b>3. Model p-values (logistic regression)</b>", BODY))
    ct = bl.coef_table()
    has_refit = perf.get("testable")
    if has_refit:
        rp = np.asarray(perf["refit"].pvalues)[1:]; rc = np.asarray(perf["refit"].params)[1:]
    hdr = ["Predictor", "Baseline coef", "Baseline p", "Odds ratio"] + (["Refit coef", "Refit p"] if has_refit else [])
    rows = [hdr]
    for i, (f, r) in enumerate(ct.iterrows()):
        row = [E.LABELS[f], f"{r.coef:.4f}", f"{r.p:.4f}" + (" *" if r.p < 0.05 else ""), f"{r.OR:.3f}"]
        if has_refit:
            row += [f"{rc[i]:.4f}", f"{rp[i]:.4f}" + (" *" if rp[i] < 0.05 else "")]
        rows.append(row)
    w = [1.6, 1.0, 1.0, 0.9, 1.0, 1.0] if has_refit else [2.2, 1.6, 1.6, 1.6]
    s.append(_table(rows, [x * inch for x in w]))
    s.append(Paragraph(f"* p &lt; 0.05. Baseline model trained on 70% of the original Heart Disease file "
                       f"({len(bl.train)} rows), validated on the other 30% (AUC {bl.auc:.3f}). currentSmoker and diaBP "
                       "were left out because they overlap with cigsPerDay and sysBP (multicollinearity).", SMALL))

    s.append(KeepTogether([Paragraph("<b>4. Data cleaning log</b>", BODY)] +
                          [Paragraph("&bull; " + l, CELL) for l in res["log"]]))
    doc.build(s)
    return buf.getvalue()
