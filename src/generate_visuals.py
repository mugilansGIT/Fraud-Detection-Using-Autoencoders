import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save(project: Path):
    figures = project / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(project / "data" / "raw" / "creditcard.csv")

    counts = frame["Class"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7,4))
    ax.bar(["Normal","Fraud"], [counts.get(0,0),counts.get(1,0)], color=["#4F78A8","#E45756"])
    ax.set_yscale("log"); ax.set_title("Transaction Class Distribution"); ax.set_ylabel("Count (log scale)")
    fig.tight_layout(); fig.savefig(figures/"class_distribution.png",dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,4))
    ax.hist(frame["Amount"],bins=100,color="#3B82F6"); ax.set_yscale("log")
    ax.set_title("Transaction Amount Distribution"); ax.set_xlabel("Amount")
    fig.tight_layout(); fig.savefig(figures/"amount_distribution.png",dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,4))
    ax.boxplot([frame.loc[frame["Class"]==0,"Amount"],frame.loc[frame["Class"]==1,"Amount"]],
               tick_labels=["Normal","Fraud"],showfliers=False)
    ax.set_title("Transaction Amount by Class"); ax.set_ylabel("Amount")
    fig.tight_layout(); fig.savefig(figures/"amount_by_class.png",dpi=160); plt.close(fig)

    cols=[f"V{i}" for i in range(1,29)] + ["Amount","Time","Class"]
    fig, ax=plt.subplots(figsize=(12,10))
    corr=frame[cols].corr()
    image=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
    fig.colorbar(image,ax=ax,fraction=.046,pad=.04)
    ax.set_xticks(range(len(cols)),cols,rotation=90); ax.set_yticks(range(len(cols)),cols)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout(); fig.savefig(figures/"correlation_heatmap.png",dpi=160); plt.close(fig)

    sample=frame.sample(n=min(30000,len(frame)),random_state=42)
    fig,axes=plt.subplots(7,4,figsize=(16,16))
    for i,col in enumerate([f"V{i}" for i in range(1,29)]):
        ax=axes.flat[i]
        ax.hist(sample.loc[sample["Class"]==0,col],bins=35,alpha=.55,density=True,color="#4F78A8")
        ax.hist(sample.loc[sample["Class"]==1,col],bins=35,alpha=.55,density=True,color="#E45756")
        ax.set_title(col)
    fig.tight_layout(); fig.savefig(figures/"feature_distributions.png",dpi=160); plt.close(fig)

    history=pd.read_csv(project/"reports"/"training_history.csv")
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(history["epoch"],history["train_mse"],marker="o")
    ax.set_title("Autoencoder Training Loss"); ax.set_xlabel("Epoch"); ax.set_ylabel("MSE")
    fig.tight_layout(); fig.savefig(figures/"training_loss.png",dpi=160); plt.close(fig)

    test=pd.read_csv(project/"reports"/"test_predictions.csv")
    ae=json.loads((project/"reports"/"evaluation_report.json").read_text())
    threshold=ae["threshold"]
    fig,ax=plt.subplots(figsize=(8,4))
    ax.hist(test.loc[test["actual"]==0,"reconstruction_error"],bins=100,alpha=.65,label="Normal",density=True)
    ax.hist(test.loc[test["actual"]==1,"reconstruction_error"],bins=100,alpha=.65,label="Fraud",density=True)
    ax.axvline(threshold,color="red",linestyle="--",label="Threshold")
    ax.set_title("Reconstruction Error Distribution"); ax.set_xlabel("Mean squared reconstruction error"); ax.legend()
    fig.tight_layout(); fig.savefig(figures/"reconstruction_error_distribution.png",dpi=160); plt.close(fig)

    cm=ae["confusion_matrix"]
    fig,ax=plt.subplots(figsize=(5,4))
    image=ax.imshow(cm,cmap="Blues")
    for i in range(2):
        for j in range(2): ax.text(j,i,str(cm[i][j]),ha="center",va="center")
    ax.set_xticks([0,1],["Normal","Fraud"]); ax.set_yticks([0,1],["Normal","Fraud"])
    ax.set_title("Autoencoder Confusion Matrix"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.tight_layout(); fig.savefig(figures/"confusion_matrix.png",dpi=160); plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,5))
    ax.plot(ae["pr_curve_recall"],ae["pr_curve_precision"],lw=2)
    ax.set_title("Autoencoder Precision-Recall Curve"); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    fig.tight_layout(); fig.savefig(figures/"precision_recall_curve.png",dpi=160); plt.close(fig)

    comparisons=json.loads((project/"reports"/"model_comparison.json").read_text())
    fig,ax=plt.subplots(figsize=(8,5))
    bars=ax.bar([x["name"] for x in comparisons],[x["f1"] for x in comparisons],color=["#2563EB","#10B981","#F59E0B"])
    ax.bar_label(bars,fmt="%.4f"); ax.set_title("Model Comparison: F1-Score"); ax.set_ylabel("F1-score")
    fig.tight_layout(); fig.savefig(figures/"model_comparison.png",dpi=160); plt.close(fig)

    thresholds=json.loads((project/"reports"/"threshold_comparison.json").read_text())
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot([x["threshold"] for x in thresholds],[x["f1"] for x in thresholds],marker="o")
    ax.set_title("Threshold Comparison"); ax.set_xlabel("Threshold"); ax.set_ylabel("F1-score"); ax.grid(True,alpha=.3)
    for x in thresholds: ax.annotate(f"{x['percentile']:.1f}",(x["threshold"],x["f1"]),xytext=(5,5),textcoords="offset points")
    fig.tight_layout(); fig.savefig(figures/"threshold_comparison.png",dpi=160); plt.close(fig)


if __name__=="__main__":
    save(Path(__file__).resolve().parents[1])
