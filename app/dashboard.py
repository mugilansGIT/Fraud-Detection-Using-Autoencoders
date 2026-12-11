import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.predict import load_artifacts, predict_csv_in_chunks, predict_frame

st.set_page_config(
    page_title="AI Fraud Detection",
    page_icon=":material/security:",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
REPORT_DIR = PROJECT / "reports"
MAX_UPLOAD_ROWS = 300_000
UPLOAD_CHUNK_ROWS = 10_000


@st.cache_resource
def get_model_artifacts():
    return load_artifacts(PROJECT)


@st.cache_data(show_spinner=False)
def get_json(filename: str):
    with (REPORT_DIR / filename).open(encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def get_test_predictions():
    return pd.read_csv(REPORT_DIR / "test_predictions.csv")


@st.cache_data(show_spinner=False)
def get_raw_transactions():
    return pd.read_csv(PROJECT / "data" / "raw" / "creditcard.csv", usecols=FEATURE_COLUMNS)


model, scaler, feature_columns, threshold = get_model_artifacts()
evaluation = get_json("evaluation_report.json")
comparison = get_json("model_comparison.json")
threshold_comparison = get_json("threshold_comparison.json")
matched_comparison_path = REPORT_DIR / "matched_budget_comparison.json"
matched_comparison = get_json("matched_budget_comparison.json") if matched_comparison_path.exists() else None
test_predictions = get_test_predictions()


def page_heading(title: str, subtitle: str, icon: str):
    st.title(title, icon=icon)
    st.caption(subtitle)


def metric_row(items):
    with st.container(horizontal=True):
        for label, value, help_text in items:
            st.metric(label, value, help=help_text, border=True)


def make_model_table(rows, metric="F1"):
    metric_key = {"Precision": "precision", "Recall": "recall", "F1": "f1", "PR-AUC": "average_precision_pr_auc"}[metric]
    return pd.DataFrame([
        {
            "Model": row["name"],
            "Precision": row["precision"],
            "Recall": row["recall"],
            "F1-score": row["f1"],
            "PR-AUC": row["average_precision_pr_auc"],
            "Fraud caught": f"{row['known_fraud_cases_detected']} / {row['known_fraud_cases']}",
            "Alerts": row["total_flagged_transactions"],
            "Selected metric": row[metric_key],
        }
        for row in rows
    ])


def overview_page():
    page_heading(
        "Fraud operations",
        "Unsupervised transaction anomaly monitoring powered by a PyTorch autoencoder.",
        ":material/dashboard:",
    )
    with st.container(border=True):
        left, right = st.columns([3, 1], vertical_alignment="center")
        with left:
            st.subheader("Model status")
            st.write("The autoencoder and saved preprocessing artifacts are loaded and ready for scoring.")
            st.caption("Model: dense autoencoder · 30 input features · calibration threshold: 99.5th percentile")
        with right:
            st.badge("Artifacts loaded", icon=":material/check_circle:", color="green")

    metric_row([
        ("Test transactions", f"{evaluation['test_rows']:,}", "Transactions in the held-out evaluation partition."),
        ("Flagged for review", f"{evaluation['total_flagged_transactions']:,}", "Flagged using the saved calibration threshold."),
        ("Known fraud caught", f"{evaluation['known_fraud_cases_detected']} / {evaluation['known_fraud_cases']}", "Held-out labels are used for reporting metrics only."),
        ("F1-score", f"{evaluation['f1']:.3f}", "Harmonic mean of precision and recall."),
    ])

    left, right = st.columns([1.3, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Compare model performance")
            metric = st.segmented_control("Metric", ["F1", "Precision", "Recall", "PR-AUC"], default="F1")
            metric = metric or "F1"
            model_frame = make_model_table(comparison, metric)
            chart = px.bar(
                model_frame,
                x="Model",
                y="Selected metric",
                color="Model",
                text="Selected metric",
                color_discrete_sequence=["#60A5FA", "#34D399", "#FBBF24"],
                title=f"{metric} across evaluated models",
            )
            chart.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            chart.update_layout(showlegend=False, yaxis_range=[0, 1], margin=dict(t=55, b=10))
            st.plotly_chart(chart, width="stretch", alt=f"{metric} comparison across anomaly detection models")
    with right:
        with st.container(border=True):
            st.subheader("Alert volume")
            flagged = int(evaluation["total_flagged_transactions"])
            normal = int(evaluation["test_rows"] - flagged)
            donut = go.Figure(go.Pie(
                labels=["Flagged", "Not flagged"],
                values=[flagged, normal],
                hole=0.68,
                marker_colors=["#F87171", "#334155"],
                textinfo="label+percent",
            ))
            donut.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=300)
            st.plotly_chart(donut, width="stretch", alt="Share of held-out transactions flagged for review")

    with st.container(border=True):
        st.subheader("Highest anomaly scores")
        top = test_predictions.nlargest(8, "reconstruction_error").copy()
        top = top.rename(columns={
            "index": "Transaction ID",
            "reconstruction_error": "Anomaly score",
            "predicted": "Flagged",
        }).drop(columns=["actual"], errors="ignore")
        top["Flagged"] = top["Flagged"].map({0: "No", 1: "Yes"})
        st.dataframe(
            top,
            column_config={"Anomaly score": st.column_config.NumberColumn(format="%.5f")},
            hide_index=True,
            alt="Transactions with the highest reconstruction error scores",
        )
    st.caption("An anomaly is a review signal, not proof that a transaction is fraudulent.")


def monitoring_page():
    page_heading(
        "Transaction monitoring",
        "Search, filter, and sort held-out transactions by their reconstruction error.",
        ":material/manage_search:",
    )
    status_filter = st.segmented_control(
        "Show transactions",
        ["All", "Flagged", "Normal"],
        default="Flagged",
    ) or "Flagged"
    controls = st.columns([2, 1, 1], vertical_alignment="bottom")
    with controls[0]:
        search = st.text_input("Find transaction ID", placeholder="Type an ID or part of one", icon=":material/search:")
    with controls[1]:
        sort_order = st.selectbox("Order by score", ["Highest first", "Lowest first"])
    with controls[2]:
        row_limit = st.selectbox("Rows to display", [25, 50, 100, 250], index=1)

    monitor = test_predictions.rename(columns={
        "index": "Transaction ID",
        "reconstruction_error": "Anomaly score",
        "predicted": "Prediction",
    }).copy()
    monitor["Status"] = monitor["Prediction"].map({0: "Normal", 1: "Flagged"})
    monitor["Threshold"] = threshold
    if status_filter != "All":
        monitor = monitor[monitor["Status"] == status_filter]
    if search:
        monitor = monitor[monitor["Transaction ID"].astype(str).str.contains(search, regex=False)]
    monitor = monitor.sort_values("Anomaly score", ascending=(sort_order == "Lowest first")).head(row_limit)
    monitor = monitor[["Transaction ID", "Anomaly score", "Threshold", "Status"]]

    metric_row([
        ("Matching transactions", f"{len(monitor):,}", "Count after applying the current filters and row limit."),
        ("Saved threshold", f"{threshold:.4f}", "Computed from unlabeled calibration data."),
    ])
    st.dataframe(
        monitor,
        column_config={
            "Transaction ID": st.column_config.NumberColumn(format="%d"),
            "Anomaly score": st.column_config.NumberColumn(format="%.6f"),
            "Threshold": st.column_config.NumberColumn(format="%.6f"),
            "Status": st.column_config.TextColumn(),
        },
        hide_index=True,
        height=520,
        alt="Filterable transaction anomaly monitoring results",
    )
    st.download_button(
        "Download current results",
        data=monitor.to_csv(index=False),
        file_name="filtered_transaction_monitor.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def investigation_page():
    page_heading(
        "Transaction investigation",
        "Inspect why an individual transaction received its anomaly score.",
        ":material/troubleshoot:",
    )
    status = st.segmented_control("Browse", ["Flagged", "All"], default="Flagged") or "Flagged"
    candidate_frame = test_predictions.copy()
    if status == "Flagged":
        candidate_frame = candidate_frame[candidate_frame["predicted"] == 1]
    candidate_frame = candidate_frame.sort_values("reconstruction_error", ascending=False)
    options = candidate_frame["index"].astype(int).tolist()
    if not options:
        st.info("No transactions match the selected view.")
        return
    options = options[:500]
    display_options = {
        int(row["index"]): f"Transaction {int(row['index']):,} · score {row['reconstruction_error']:.4f}"
        for _, row in candidate_frame.head(500).iterrows()
    }
    selected_id = st.selectbox(
        "Select a transaction",
        options,
        format_func=lambda value: display_options.get(value, str(value)),
        help="Flagged transactions are ranked by anomaly score.",
    )
    threshold_factor = st.slider(
        "What-if alert threshold",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.05,
        help="Explore how a different cutoff changes this transaction's status. This does not alter saved model results.",
    )
    threshold_used = threshold * threshold_factor
    raw = get_raw_transactions()
    row_frame = raw.iloc[[int(selected_id)]][feature_columns]
    scores, predictions, feature_errors, top_features, top_values = predict_frame(
        row_frame, model, scaler, feature_columns, threshold_used
    )
    score = float(scores[0])
    is_flagged = bool(predictions[0])
    metric_row([
        ("Anomaly score", f"{score:.5f}", "Mean squared reconstruction error across model inputs."),
        ("Active what-if threshold", f"{threshold_used:.5f}", "The saved threshold multiplied by your selected sensitivity."),
        ("Score / threshold", f"{score / threshold_used:.2f}×", "Above 1.0× is flagged at the selected what-if threshold."),
    ])
    if is_flagged:
        st.warning("Flagged for review: this transaction exceeds the selected threshold.", icon=":material/warning:")
    else:
        st.success("Not flagged at the selected threshold.", icon=":material/check_circle:")

    contributors = pd.DataFrame({
        "Feature": top_features[0],
        "Squared reconstruction error": top_values[0],
    }).sort_values("Squared reconstruction error")
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Largest reconstruction discrepancies")
            chart = px.bar(
                contributors,
                x="Squared reconstruction error",
                y="Feature",
                orientation="h",
                color="Squared reconstruction error",
                color_continuous_scale=["#1E3A5F", "#38BDF8", "#F87171"],
            )
            chart.update_layout(showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(chart, width="stretch", alt="Five features contributing most to reconstruction error")
    with right:
        with st.container(border=True):
            st.subheader("Investigation notes")
            st.write(f"Transaction ID: **{int(selected_id):,}**")
            st.write(f"Model: **PyTorch autoencoder**")
            st.write(f"Input features: **{len(feature_columns)}**")
            st.caption("Feature contributions explain differences between input and reconstruction. They are not confirmed causes of fraud.")


def performance_page():
    page_heading(
        "Model performance",
        "Review held-out evaluation metrics, threshold assumptions, and model trade-offs.",
        ":material/monitoring:",
    )
    compare_mode = st.segmented_control(
        "Comparison basis",
        ["Configured thresholds", "Matched 0.5% calibration budget"],
        default="Configured thresholds" if matched_comparison is None else "Matched 0.5% calibration budget",
    )
    rows = comparison
    if compare_mode == "Matched 0.5% calibration budget" and matched_comparison is not None:
        rows = matched_comparison
    elif compare_mode == "Matched 0.5% calibration budget":
        st.info("Matched-budget results are not available in the reports directory.")

    metric = st.segmented_control("Highlight metric", ["F1", "Precision", "Recall", "PR-AUC"], default="F1") or "F1"
    model_frame = make_model_table(rows, metric)
    metric_row([
        ("Autoencoder precision", f"{evaluation['precision']:.2%}", "Precision at the saved autoencoder threshold."),
        ("Autoencoder recall", f"{evaluation['recall']:.2%}", "Recall at the saved autoencoder threshold."),
        ("Autoencoder PR-AUC", f"{evaluation['average_precision_pr_auc']:.4f}", "Average precision summarizes the precision-recall curve."),
        ("False-positive rate", f"{evaluation['false_positive_rate']:.2%}", "False positives divided by all actual normal transactions."),
    ])

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader(f"{metric} by model")
            chart = px.bar(
                model_frame,
                x="Model",
                y="Selected metric",
                color="Model",
                text="Selected metric",
                color_discrete_sequence=["#60A5FA", "#34D399", "#FBBF24"],
            )
            chart.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            chart.update_layout(showlegend=False, yaxis_range=[0, 1], margin=dict(t=20, b=5))
            st.plotly_chart(chart, width="stretch", alt=f"{metric} scores for each evaluated model")
    with right:
        with st.container(border=True):
            st.subheader("Confusion matrix")
            matrix = evaluation["confusion_matrix"]
            heatmap = go.Figure(go.Heatmap(
                z=matrix,
                x=["Predicted normal", "Predicted fraud"],
                y=["Actual normal", "Actual fraud"],
                text=matrix,
                texttemplate="%{text}",
                colorscale=[[0, "#0F172A"], [1, "#2563EB"]],
                showscale=False,
            ))
            heatmap.update_layout(height=320, margin=dict(t=10, b=10))
            st.plotly_chart(heatmap, width="stretch", alt="Autoencoder confusion matrix on held-out data")

    with st.container(border=True):
        st.subheader("Precision-recall curves")
        curve = go.Figure()
        for row in comparison:
            curve.add_trace(go.Scatter(
                x=row["pr_curve_recall"],
                y=row["pr_curve_precision"],
                mode="lines",
                name=row["name"],
            ))
        curve.update_layout(
            xaxis_title="Recall",
            yaxis_title="Precision",
            yaxis=dict(range=[0, 1]),
            legend_title="Model",
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(curve, width="stretch", alt="Precision versus recall curves for all anomaly models")

    with st.container(border=True):
        st.subheader("Model comparison details")
        st.dataframe(
            model_frame.drop(columns=["Selected metric"]),
            column_config={
                "Precision": st.column_config.NumberColumn(format="%.2%"),
                "Recall": st.column_config.NumberColumn(format="%.2%"),
                "F1-score": st.column_config.NumberColumn(format="%.4f"),
                "PR-AUC": st.column_config.NumberColumn(format="%.4f"),
            },
            hide_index=True,
            alt="Evaluation metrics for each anomaly detection model",
        )
    st.caption("Accuracy is not emphasized because the dataset is highly imbalanced.")


def upload_page():
    page_heading(
        "Score a transaction file",
        "Score up to 300,000 transactions per file with bounded-memory batch inference.",
        ":material/upload_file:",
    )
    with st.container(border=True):
        st.markdown("**Required fields**")
        st.caption("V1–V28, Time, and Amount. A Class column is not required and is ignored if supplied.")
        sample = pd.DataFrame([{name: 0.0 for name in feature_columns}])
        st.download_button(
            "Download CSV template",
            data=sample.to_csv(index=False),
            file_name="transaction_upload_template.csv",
            mime="text/csv",
            icon=":material/download:",
        )

    uploaded_file = st.file_uploader(
        "Choose a transaction CSV",
        type=["csv"],
        key="transaction_upload",
        help="Maximum 300,000 rows and 300 MB per upload. Rows are scored in 10,000-row batches.",
    )
    if uploaded_file is None:
        st.info("Choose a CSV file to begin. Predictions run locally with the saved model; no retraining occurs.")
        return

    score_clicked = st.button(
        "Validate and score file",
        type="primary",
        icon=":material/bolt:",
        key="score_upload",
    )
    if score_clicked:
        st.session_state.pop("upload_results", None)
        st.session_state.pop("upload_download", None)
        if uploaded_file.size > 300 * 1024 * 1024:
            st.error("This file exceeds the 300 MB upload limit.")
            return
        uploaded_file.seek(0)
        progress = st.progress(0, text=f"Processed 0 / {MAX_UPLOAD_ROWS:,} rows (maximum)")
        try:
            with st.status("Validating and scoring transactions...", expanded=True) as status:
                results = predict_csv_in_chunks(
                    uploaded_file,
                    model,
                    scaler,
                    feature_columns,
                    threshold,
                    max_rows=MAX_UPLOAD_ROWS,
                    chunk_size=UPLOAD_CHUNK_ROWS,
                    on_progress=lambda count: progress.progress(
                        min(count / MAX_UPLOAD_ROWS, 0.99),
                        text=f"Processed {count:,} / {MAX_UPLOAD_ROWS:,} rows (maximum)",
                    ),
                )
                status.update(label=f"Scored {len(results):,} transactions", state="complete")
            progress.empty()
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            progress.empty()
            st.error(str(error))
            return

        st.session_state["upload_results"] = results
        st.session_state["upload_download"] = results.to_csv(index=False).encode("utf-8")
        st.session_state["upload_filename"] = uploaded_file.name

    result = st.session_state.get("upload_results")
    if result is None:
        st.caption("Results will appear here after scoring. Large files are processed in bounded batches.")
        return

    flagged_count = int((result["Prediction"] == 1).sum())
    metric_row([
        ("Transactions scored", f"{len(result):,}", "Rows successfully validated and scored."),
        ("Flagged", f"{flagged_count:,}", "Transactions above the saved calibration threshold."),
        ("Flag rate", f"{flagged_count / len(result):.2%}", "Share of uploaded rows flagged."),
    ])

    filter_status = st.segmented_control(
        "Show scored rows",
        ["All", "Flagged", "Normal"],
        default="Flagged",
        key="upload_status_filter",
    ) or "Flagged"
    controls = st.columns([2, 1, 1], vertical_alignment="bottom")
    with controls[0]:
        search = st.text_input("Search transaction ID", placeholder="Type an ID", key="upload_search")
    with controls[1]:
        order = st.selectbox("Order by score", ["Highest first", "Lowest first"], key="upload_sort")
    with controls[2]:
        row_limit = st.selectbox("Preview rows", [25, 50, 100, 250, 500], index=2, key="upload_rows")
    visible = result if filter_status == "All" else result[result["Status"] == filter_status]
    if search:
        visible = visible[visible["Transaction ID"].astype(str).str.contains(search, regex=False)]
    visible = visible.sort_values(
        "Reconstruction error",
        ascending=(order == "Lowest first"),
    ).head(row_limit)
    st.dataframe(
        visible,
        column_config={
            "Transaction ID": st.column_config.NumberColumn(format="%d"),
            "Reconstruction error": st.column_config.NumberColumn(format="%.6f"),
            "Threshold": st.column_config.NumberColumn(format="%.6f"),
        },
        hide_index=True,
        height=420,
        alt="Scored uploaded transaction rows",
    )
    st.download_button(
        "Download scored CSV",
        data=st.session_state["upload_download"],
        file_name="scored_transactions.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.caption(
        f"Results for {st.session_state.get('upload_filename', 'uploaded file')}. "
        "Top feature discrepancies are model explanations, not confirmed causes of fraud."
    )


with st.sidebar:
    st.title("Fraud intelligence", anchor=False)
    st.caption("Transaction anomaly workspace")
    st.badge("Model ready", icon=":material/check_circle:", color="green")
    st.metric("Calibration threshold", f"{threshold:.4f}")
    st.caption("Navigation pages are grouped above. Use the monitoring filters to narrow the review queue.")

navigation = st.navigation({
    "Monitor": [
        st.Page(overview_page, title="Overview", icon=":material/dashboard:", default=True),
        st.Page(monitoring_page, title="Transactions", icon=":material/manage_search:"),
        st.Page(investigation_page, title="Investigate", icon=":material/troubleshoot:"),
    ],
    "Insights": [
        st.Page(performance_page, title="Model performance", icon=":material/monitoring:"),
        st.Page(upload_page, title="Score a CSV", icon=":material/upload_file:"),
    ],
})
navigation.run()
