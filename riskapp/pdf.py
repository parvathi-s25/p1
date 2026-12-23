"""Builds the PDF version of a governance report with reportlab."""

from io import BytesIO

from django.utils import timezone
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from xml.sax.saxutils import escape

from . import compliance_config as cfg

TIER_COLOURS = ["#1b7f4b", "#9a6b00", "#c2410c", "#b91c1c"]
INK, MUTED, RULE = colors.HexColor("#1f2937"), colors.HexColor("#6b7280"), colors.HexColor("#d1d5db")


def _styles():
    s = getSampleStyleSheet()
    base = ParagraphStyle("base", parent=s["Normal"], fontName="Helvetica", fontSize=9.5, leading=13,
                          textColor=INK, alignment=TA_LEFT)
    return {
        "base": base,
        "small": ParagraphStyle("small", parent=base, fontSize=8.5, leading=11.5),
        "muted": ParagraphStyle("muted", parent=base, fontSize=8.5, textColor=MUTED),
        "title": ParagraphStyle("title", parent=base, fontName="Helvetica-Bold", fontSize=17, leading=21),
        "h2": ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=11.5, leading=15,
                             spaceBefore=10, spaceAfter=4),
        "cell_b": ParagraphStyle("cell_b", parent=base, fontName="Helvetica-Bold", fontSize=7.8, leading=10.5),
    }


def _table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5),
                  ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f4f6"))]
    t.setStyle(TableStyle(style))
    return t


def build_report_pdf(report):
    st = _styles()
    P = lambda text, style="small": Paragraph(escape(str(text)), st[style])  # noqa: E731
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"Governance report - {report.system_name}", author="AI Risk Governance")
    W = doc.width
    tier_colour = TIER_COLOURS[report.risk_tier or 0]
    story = [
        Paragraph("AI Risk Governance Report", st["title"]),
        Paragraph(escape(f"{report.system_name}  |  {report.domain}  |  report #{report.pk}  |  "
                         f"{timezone.localtime(report.created_at):%d %b %Y %H:%M}  |  by {report.owner.username}"),
                  st["muted"]),
        Spacer(1, 8),
        Paragraph(f'Final risk tier: <font color="{tier_colour}"><b>{escape(report.tier_label.upper())}</b></font>'
                  f'&nbsp;&nbsp;&nbsp;Compliance-violation probability: <b>{report.violation_probability:.1%}</b>',
                  ParagraphStyle("big", parent=st["base"], fontSize=12, leading=16)),
    ]
    if report.description:
        story.append(P(report.description, "base"))
    if report.prohibited_practice:
        story += [Spacer(1, 4), P(f"{cfg.PROHIBITED_PRACTICE['id']} ({cfg.PROHIBITED_PRACTICE['article']}): "
                                  f"{cfg.PROHIBITED_PRACTICE['explanation']} Model-predicted tier: "
                                  f"{report.model_tier_label}.", "base")]

    story.append(Paragraph("Inputs (0-100)", st["h2"]))
    rows = [["Input", "Value"], ["Domain", report.domain]]
    rows += [[label, "-" if v is None else str(v)] for label, v in report.input_rows]
    rows.append(["Prohibited practice (Art. 5)", "Yes" if report.prohibited_practice else "No"])
    story.append(_table(rows, [W * 0.4, W * 0.15]))

    story.append(Paragraph("Model probabilities by tier", st["h2"]))
    rows = [["Tier", "Random Forest", "Tabular ResNet", "Ensemble"]]
    rows += [[t, f"{a:.1%}", f"{b:.1%}", f"{c:.1%}"] for t, a, b, c in report.prob_rows]
    story.append(_table(rows, [W * 0.25] * 4))

    story.append(Paragraph(f"Top SHAP drivers (explaining the {report.model_tier_label} prediction)", st["h2"]))
    rows = [["Feature", "Value", "RF SHAP", "ResNet SHAP", "Ensemble SHAP", "Effect"]]
    rows += [[d["label"], str(d["value"]), f"{d['rf_shap']:+.4f}", f"{d['resnet_shap']:+.4f}",
              f"{d['shap']:+.4f}", f"{d['direction']} {report.model_tier_label}"] for d in report.shap_drivers]
    story.append(_table(rows, [W * 0.24, W * 0.12, W * 0.14, W * 0.15, W * 0.16, W * 0.19]))

    story.append(Paragraph(f"EU AI Act rules fired ({len(report.fired_rules)} of {len(cfg.RULES)})", st["h2"]))
    if report.fired_rules:
        rows = [["Rule", "Article", "Weight", "Reason"]]
        rows += [[P(r["id"], "cell_b"), r["article"], f"{r['weight']:.2f}", P(r["reason"])] for r in report.fired_rules]
        story.append(_table(rows, [W * 0.34, W * 0.08, W * 0.08, W * 0.50]))
    else:
        story.append(P("No rule fired.", "base"))
    story.append(Spacer(1, 3))
    story.append(P(f"Violation probability = sigmoid({cfg.BIAS} + sum of fired weights) = "
                   f"sigmoid({report.rule_logit:.2f}) = {report.violation_probability:.4f}", "muted"))

    story.append(Paragraph("Summary", st["h2"]))
    story.append(P(report.summary, "base"))
    story.append(P(f"Summary source: {report.summary_source}", "muted"))
    info = report.model_info or {}
    story += [Spacer(1, 10), P(f"Models trained {info.get('trained_at', '-')}; versions {info.get('versions', '-')}. "
                                "Synthetic training data; this report supports, but does not replace, a legal "
                                "conformity assessment.", "muted")]
    doc.build(story)
    return buf.getvalue()
