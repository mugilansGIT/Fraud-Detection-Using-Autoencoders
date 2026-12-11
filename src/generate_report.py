import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#102A43")
BLUE = colors.HexColor("#2563EB")


def _footer(canvas: Canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.line(36, 27, A4[0] - 36, 27)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(36, 15, "Fraud Detection Using Autoencoders | Capstone Report")
    canvas.drawRightString(A4[0] - 36, 15, f"Page {doc.page}")
    canvas.restoreState()


def _table_style():
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEADING", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])


def generate(project: Path):
    report_dir = project / "reports"
    figures = report_dir / "figures"
    report_path = report_dir / "technical_report.pdf"
    ae = json.loads((report_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    comparisons = json.loads((report_dir / "model_comparison.json").read_text(encoding="utf-8"))
    thresholds = json.loads((report_dir / "threshold_comparison.json").read_text(encoding="utf-8"))
    matched_path = report_dir / "matched_budget_comparison.json"
    matched = json.loads(matched_path.read_text(encoding="utf-8")) if matched_path.exists() else None

    doc = SimpleDocTemplate(
        str(report_path),
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=26,
        bottomMargin=34,
        title="Fraud Detection Using Autoencoders",
        author="AI/ML Capstone Project",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=23,
        alignment=TA_CENTER,
        textColor=NAVY,
        spaceAfter=2,
    ))
    styles.add(ParagraphStyle(
        name="ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#486581"),
        spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="Section",
        parent=styles["Heading2"],
        fontSize=11,
        leading=12,
        textColor=NAVY,
        spaceBefore=5,
        spaceAfter=3,
        keepWithNext=True,
    ))
    styles.add(ParagraphStyle(
        name="Compact",
        parent=styles["BodyText"],
        fontSize=7.8,
        leading=9.4,
        spaceAfter=3,
    ))
    styles.add(ParagraphStyle(
        name="SmallCaption",
        parent=styles["BodyText"],
        fontSize=7,
        leading=8,
        textColor=colors.HexColor("#475569"),
        spaceAfter=4,
    ))

    story = [
        Paragraph("Fraud Detection Using Autoencoders", styles["ReportTitle"]),
        Paragraph("Unsupervised anomaly detection · Technical report", styles["ReportSubtitle"]),
        Paragraph("Abstract", styles["Section"]),
        Paragraph(
            "This project learns transaction patterns without feeding fraud labels to the anomaly models. "
            "A PyTorch autoencoder scores transactions by reconstruction error; Isolation Forest and One-Class SVM "
            "provide baselines. Calibration data sets the alert threshold, while held-out labels measure final performance.",
            styles["Compact"],
        ),
        Paragraph("Dataset and methodology", styles["Section"]),
        Paragraph(
            "The supplied Kaggle-format Credit Card Fraud Detection data has 284,807 rows, 30 numeric features, "
            "and 492 labeled fraud cases. A random, label-independent split assigned 60% to training, 20% to calibration, "
            "and 20% to held-out testing (56,962 transactions, 93 fraud cases). `Class` was excluded from model inputs; "
            "it was used for descriptive EDA and final metrics. The training sample was not label-filtered and may include fraud.",
            styles["Compact"],
        ),
        Paragraph("Preprocessing and model", styles["Section"]),
        Paragraph(
            "The 30 inputs are V1–V28, Time, and Amount. StandardScaler was fitted only on training data and then reused "
            "unchanged for calibration and test. The autoencoder uses a 30–16–8–4 encoder and 4–8–16–30 decoder with ReLU, "
            "MSE loss, Adam (learning rate 0.001), weight decay 0.00001, batch size 1,024, seed 42, and 30 epochs. "
            "For runtime stability it trained on a reproducible 50,000-row sample from the unlabeled training partition.",
            styles["Compact"],
        ),
        Image(str(figures / "training_loss.png"), width=5.2 * inch, height=1.5 * inch),
        Paragraph("Training loss across 30 epochs.", styles["SmallCaption"]),
        PageBreak(),
        Paragraph("Reconstruction error and threshold", styles["Section"]),
        Paragraph(
            f"For each transaction the anomaly score is mean squared error across the 30 scaled features. "
            f"The saved threshold is {ae['threshold']:.5f}, the {ae['calibration_percentile']:.1f}th percentile "
            "of unlabeled calibration scores. This was fixed without using fraud labels. The 99th, 99.5th, and "
            "99.9th percentile alternatives are compared below using test labels only to report their resulting metrics; "
            "they were not used to change the saved threshold.",
            styles["Compact"],
        ),
        Image(str(figures / "reconstruction_error_distribution.png"), width=5.2 * inch, height=1.5 * inch),
        Paragraph("Held-out reconstruction score distributions; vertical line is the saved threshold.", styles["SmallCaption"]),
        Paragraph("Evaluation at configured model settings", styles["Section"]),
    ]

    result_rows = [["Model", "Precision", "Recall", "F1", "Fraud caught"]]
    for row in comparisons:
        result_rows.append([
            row["name"],
            f"{row['precision']:.3f}",
            f"{row['recall']:.3f}",
            f"{row['f1']:.3f}",
            f"{row['known_fraud_cases_detected']} / {row['known_fraud_cases']}",
        ])
    results_table = Table(result_rows, colWidths=[1.55 * inch, 0.8 * inch, 0.8 * inch, 0.7 * inch, 1.25 * inch])
    results_table.setStyle(_table_style())
    story += [
        results_table,
        Spacer(1, 4),
        Paragraph(
            f"At its saved threshold the autoencoder achieved precision {ae['precision']:.2%}, "
            f"recall {ae['recall']:.2%}, F1 {ae['f1']:.4f}, and caught "
            f"{ae['known_fraud_cases_detected']} of {ae['known_fraud_cases']} known fraud cases "
            f"({ae['false_positives']} false positives).",
            styles["Compact"],
        ),
        Paragraph("Threshold trade-offs", styles["Section"]),
    ]

    threshold_rows = [["Calibration percentile", "Threshold", "Precision", "Recall", "F1", "Alerts"]]
    for row in thresholds:
        threshold_rows.append([
            f"{row['percentile']:.1f}th",
            f"{row['threshold']:.3f}",
            f"{row['precision']:.3f}",
            f"{row['recall']:.3f}",
            f"{row['f1']:.3f}",
            str(row["total_flagged_transactions"]),
        ])
    threshold_table = Table(threshold_rows, colWidths=[1.35 * inch, 0.85 * inch, 0.75 * inch, 0.65 * inch, 0.55 * inch, 0.85 * inch])
    threshold_table.setStyle(_table_style())
    story += [
        threshold_table,
        Spacer(1, 3),
        Paragraph(
            "A lower cutoff generally catches more fraud but raises false alarms; a higher cutoff reduces alert volume "
            "but can miss fraud. Precision, recall, F1, and PR-AUC are more informative than accuracy on this imbalanced dataset.",
            styles["Compact"],
        ),
        PageBreak(),
    ]

    if matched:
        story += [
            Paragraph("Matched 0.5% calibration alert-budget comparison", styles["Section"]),
            Paragraph(
                "Each model’s cutoff was set to the 99.5th percentile of its own unlabeled calibration scores, "
                "then applied to the same test observations. The same calibration alert rate does not guarantee "
                "the same alert count on unseen test data.",
                styles["Compact"],
            ),
        ]
        matched_rows = [["Model", "Precision", "Recall", "F1", "Fraud caught", "Alerts"]]
        for row in matched:
            matched_rows.append([
                row["name"],
                f"{row['precision']:.3f}",
                f"{row['recall']:.3f}",
                f"{row['f1']:.4f}",
                f"{row['known_fraud_cases_detected']} / {row['known_fraud_cases']}",
                str(row["total_flagged_transactions"]),
            ])
        matched_table = Table(matched_rows, colWidths=[1.45 * inch, 0.75 * inch, 0.65 * inch, 0.65 * inch, 1.15 * inch, 0.75 * inch])
        matched_table.setStyle(_table_style())
        story += [
            matched_table,
            Spacer(1, 5),
            Paragraph(
                "Isolation Forest gave the strongest F1 balance in the matched-budget experiment. "
                "One-Class SVM emphasized recall under its configured nu=0.005 setting, while the autoencoder "
                "had weaker detection at its selected reconstruction threshold.",
                styles["Compact"],
            ),
        ]

    story += [
        Paragraph("Limitations and conclusion", styles["Section"]),
        Paragraph(
            "Training was label-blind, not confirmed normal-only: the random training partition and its 50,000-row sample "
            "may contain fraud. Feature-level reconstruction discrepancies indicate what the model failed to reproduce; "
            "they are not causal explanations. An anomaly flag is not proof of fraud, and this prototype is not a production banking system. "
            "The experiment shows that, on this split and thresholding approach, Isolation Forest outperformed the autoencoder; "
            "thresholds can be adapted to operational false-alarm costs, but must be selected without test-label tuning.",
            styles["Compact"],
        ),
    ]

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return report_path


if __name__ == "__main__":
    print(generate(Path(__file__).resolve().parents[1]))
