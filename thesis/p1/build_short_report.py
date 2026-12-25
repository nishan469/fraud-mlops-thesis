"""Build a short design & methodology PDF (reportlab)."""
import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "P2_Short_Design_and_Methodology.pdf")
MARGIN = 0.85 * inch
TEXT_W = A4[0] - 2 * MARGIN

BASE = "Times-Roman"
BOLD = "Times-Bold"
S = {
    "title": ParagraphStyle("title", fontName=BOLD, fontSize=18, leading=24, alignment=TA_CENTER, spaceAfter=16),
    "subtitle": ParagraphStyle("subtitle", fontName=BASE, fontSize=12, leading=16, alignment=TA_CENTER, spaceAfter=10),
    "section": ParagraphStyle("section", fontName=BOLD, fontSize=13, leading=17, spaceBefore=14, spaceAfter=6, keepWithNext=1),
    "body": ParagraphStyle("body", fontName=BASE, fontSize=11, leading=15, alignment=TA_JUSTIFY, spaceAfter=6),
    "item": ParagraphStyle("item", fontName=BASE, fontSize=11, leading=15, leftIndent=22, firstLineIndent=0, spaceAfter=3, alignment=TA_JUSTIFY),
    "cell": ParagraphStyle("cell", fontName=BASE, fontSize=9, leading=11, alignment=TA_LEFT),
    "cellh": ParagraphStyle("cellh", fontName=BOLD, fontSize=9, leading=11, alignment=TA_LEFT),
    "cellc": ParagraphStyle("cellc", fontName=BASE, fontSize=9, leading=11, alignment=TA_CENTER),
    "caption": ParagraphStyle("caption", fontName=BASE, fontSize=9.5, leading=12, alignment=TA_CENTER, spaceBefore=4, spaceAfter=10),
}

def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def b(text): return f"<b>{esc(text)}</b>"
def i(text): return f"<i>{esc(text)}</i>"

def table(story, caption, header, rows, widths, col_align=None):
    story.append(Paragraph(b(caption), S["caption"]))
    hdr = [Paragraph(b(h), S["cellh"]) for h in header]
    data = [hdr]
    for r in rows:
        data.append([Paragraph(esc(str(c)), S["cellc"] if col_align and col_align[i] == "c" else S["cell"])
                     for i, c in enumerate(r)])
    t = Table(data, colWidths=[w * TEXT_W for w in widths], repeatRows=1)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.HexColor("#BBBBBB")),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if col_align:
        for i, a in enumerate(col_align):
            if a == "c":
                style.append(("ALIGN", (i, 0), (i, -1), "CENTER"))
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 8))

class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(path, pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                         topMargin=MARGIN, bottomMargin=MARGIN,
                         title="Design and Methodology — Short Report",
                         author="Mashud Hasan")
        frame = Frame(MARGIN, MARGIN, TEXT_W, A4[1] - 2 * MARGIN, id="f")
        self.addPageTemplates([PageTemplate(id="p", frames=[frame],
                            onPageEnd=lambda c, d: c.drawCentredString(A4[0]/2, 0.5*inch, str(d.page)))])
    def afterFlowable(self, f):
        pass

def main():
    story = []

    # Title
    story.append(Spacer(1, 30))
    story.append(Paragraph("Design and Methodology", S["title"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Drift-Aware Continuous Learning MLOps Framework<br/>for Financial Transaction Fraud Detection", S["subtitle"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Mashud Hasan (22299053) — Brac University, Dept. of CSE", S["subtitle"]))
    story.append(PageBreak())

    # 1. Research Design
    story.append(Paragraph("1. Research Design", S["section"]))
    story.append(Paragraph("Empirical, simulation-based investigation followed by framework design. Three guiding principles:", S["body"]))
    for t in [
        "<b>Time is respected</b> — models trained only on transactions whose labels were available before the evaluation period.",
        "<b>Deployment is simulated</b> — datasets replayed week by week with explicit label delay (0, 15, 30, 60 days).",
        "<b>Differences must survive uncertainty</b> — paired bootstrap CIs, walk-forward tuning, 5 training seeds, replication on 3 datasets.",
    ]:
        story.append(Paragraph("• " + t, S["item"]))

    # 2. Datasets
    story.append(Paragraph("2. Datasets", S["section"]))
    story.append(Paragraph("All datasets sorted by time, never shuffled. Split into history (first 50–60%) and stream (replayed).", S["body"]))
    table(story, "Table 1: Datasets used in the study",
          ["Dataset", "Records", "Time span", "Fraud rate", "Role"],
          [
              ["IEEE-CIS", "590,540", "182 days", "3.50%", "Main"],
              ["Sparkov", "1,801,969", "720 days", "0.53%", "Replication 1"],
              ["BAF", "1,000,000", "8 months", "1.10%", "Replication 2"],
          ],
          [0.15, 0.18, 0.18, 0.18, 0.31],
          col_align=["l", "c", "c", "c", "l"])

    # 3. Model
    story.append(Paragraph("3. Fraud Detection Model", S["section"]))
    story.append(Paragraph("<b>LightGBM</b> — gradient boosted trees (objective=binary, lr=0.05, num_leaves=256, min_data=100, "
                           "row_subsample=0.8, col_subsample=0.5, L2=1.0, class_weight=legit/fraud, "
                           "up to 2,000 rounds, early stopping after 100 on last 15% of training window). "
                           "Handles missing values and categoricals natively. No resampling; imbalance via class weighting.", S["body"]))

    # 4. Retraining Strategies
    story.append(Paragraph("4. Retraining Strategies Compared", S["section"]))
    table(story, "Table 2: Retraining strategies",
          ["Strategy", "When it retrains", "Training data", "Needs labels?"],
          [
              ["Static", "Never", "History before stream", "No"],
              ["Periodic expanding", "Every 14 days", "All labelled data so far", "No"],
              ["Periodic sliding", "Every 14 days", "Last 60 days of labelled data", "No"],
              ["Drift: score PSI", "PSI > 0.1 vs validation scores", "All labelled data", "No"],
              ["Drift: performance", "Live PR-AUC < (1−τ)·ref (τ=0.15)", "All or last 60 days", "Yes (delayed)"],
          ],
          [0.22, 0.28, 0.25, 0.25])

    # 5. Evaluation Metrics
    story.append(Paragraph("5. Evaluation Metrics", S["section"]))
    for t in [
        "<b>Mean weekly PR-AUC</b> (primary) — PR-AUC computed per week, then averaged; avoids mixing scores from differently calibrated models.",
        "<b>Secondary</b> — ROC-AUC, precision/recall/F1 at validation threshold, lowest weekly PR-AUC, number of retrains.",
        "<b>Drift</b> — PSI (10 bins, decile-based) on top-10 features and model scores.",
    ]:
        story.append(Paragraph("• " + t, S["item"]))

    # 6. Statistical Validation
    story.append(Paragraph("6. Statistical Validation", S["section"]))
    for t in [
        "<b>Paired day-block bootstrap</b> (500 resamples) — resamples whole days within weeks, preserves correlation; differences paired.",
        "<b>Walk-forward tuning</b> — 190 configurations, re-tuned every 4 weeks using only matured labels available at that time.",
        "<b>Training seeds</b> — 5 LightGBM seeds (42, 1, 2, 3, 4); key comparisons repeated.",
        "<b>Replication</b> — identical pipeline on Sparkov and BAF.",
    ]:
        story.append(Paragraph("• " + t, S["item"]))

    # 7. Framework Architecture
    story.append(Paragraph("7. Framework Architecture (fraud_mlops/)", S["section"]))
    story.append(Paragraph("Continuous loop every 7 days: <b>Monitor → Decide → Retrain → Gate → Serve</b>", S["body"]))
    table(story, "Table 3: Framework modules",
          ["Module", "Responsibility"],
          [
              ["config", "Typed configuration from TOML (per dataset)"],
              ["data", "Loading, caching, time-window slicing (TransactionStore)"],
              ["training", "LightGBM on window with time-ordered validation split"],
              ["model", "Scoring raw input (missing/extra columns, string categoricals)"],
              ["monitoring", "Live PR-AUC on matured labels; PSI of scores and features"],
              ["policy", "Schedule (14d) + safety net (τ=0.30, λ=3, 4-wk median) + cooldown"],
              ["registry", "MLflow runs + Model Registry (champion/previous aliases)"],
              ["pipeline", "ReplayRunner: the monitor→decide→retrain→gate→serve loop"],
              ["gate", "Challenger promoted iff AP(challenger) ≥ AP(champion) − 0.01 on production features"],
              ["serving", "FastAPI: /predict, /health, /reload"],
              ["dashboard", "Self-contained HTML from MLflow logs"],
              ["faults", "Fault injection for safeguard testing"],
          ],
          [0.18, 0.82])

    # 8. Automatic Window Selection
    story.append(Paragraph("8. Automatic Training-Window Selection", S["section"]))
    story.append(Paragraph("At each retrain: train one challenger per candidate window (60 days, all history), "
                           "score all on the same evaluation rows (recent labelled data none trained on), "
                           "promotion gate keeps the best. Extra cost: one additional training run per retrain.", S["body"]))

    # 9. Fault Injection Testing
    story.append(Paragraph("9. Fault Injection Testing", S["section"]))
    table(story, "Table 4: Faults injected into retraining jobs",
          ["Fault", "What goes wrong", "Real-world cause"],
          [
              ["Label shuffle", "Labels permuted in training window", "Misaligned join in training job"],
              ["Label loss (80%)", "Frauds recorded as legitimate", "Chargeback feed outage"],
              ["Feature unit bug", "Top-5 features ×100 in training only", "Unit change (cents/dollars)"],
              ["Upstream label shuffle", "Label store itself corrupted", "Source corruption (gate blind spot)"],
          ],
          [0.25, 0.40, 0.35])

    # Build
    doc = Doc(OUT)
    doc.multiBuild(story)
    print(f"Wrote {OUT} ({doc.page} pages)")

if __name__ == "__main__":
    main()