"""Train and evaluate failure-prediction and anomaly-detection models.

Task: predict whether an engine will fail within the next HORIZON hours.
Evaluation: train on some engines, test on completely unseen engines (no leakage).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (classification_report, roc_auc_score,
                             precision_recall_fscore_support, confusion_matrix)

from generate_data import generate, SENSORS
from features import build_features, feature_columns

HORIZON = 48        # hours ahead we want to warn
SEED = 42
os.makedirs("outputs", exist_ok=True)


def main():
    raw = generate(n_engines=30, seed=SEED)
    df = build_features(raw)
    df["fails_soon"] = (df["hours_to_failure"] <= HORIZON).astype(int)
    cols = feature_columns(df)

    # split by engine: unseen engines in the test set
    engines = df.engine_id.unique()
    train_eng, test_eng = engines[:21], engines[21:]
    train, test = df[df.engine_id.isin(train_eng)], df[df.engine_id.isin(test_eng)]
    print(f"Train: {len(train_eng)} engines, {len(train):,} rows | Test: {len(test_eng)} engines, {len(test):,} rows")
    print(f"Failure-within-{HORIZON}h rate: {df.fails_soon.mean():.1%}\n")

    # --- supervised: failure prediction ---
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 min_samples_leaf=5, n_jobs=-1, random_state=SEED)
    clf.fit(train[cols], train["fails_soon"])
    proba = clf.predict_proba(test[cols])[:, 1]
    pred = (proba >= 0.5).astype(int)
    print("=== Random Forest: failure within 48h ===")
    print(classification_report(test["fails_soon"], pred, digits=3))
    auc = roc_auc_score(test["fails_soon"], proba)
    print(f"ROC-AUC: {auc:.3f}")
    print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(test["fails_soon"], pred))

    # --- unsupervised baseline: anomaly detection trained on healthy data only ---
    healthy = train[train.hours_to_failure > 300]
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED)
    iso.fit(healthy[cols])
    anomaly_score = -iso.score_samples(test[cols])
    iso_auc = roc_auc_score(test["fails_soon"], anomaly_score)
    print(f"\nIsolation Forest (no labels) ROC-AUC for same task: {iso_auc:.3f}")

    # --- lead time: how early do we first raise a (sustained) alarm? ---
    test = test.assign(risk=proba)
    leads = []
    for eid, g in test.groupby("engine_id"):
        alarm = g[g.risk.rolling(3).min() >= 0.5]
        if len(alarm):
            leads.append(alarm.hours_to_failure.iloc[0])
    if leads:
        print(f"Engines warned: {len(leads)}/{len(test_eng)} | median warning lead time: {np.median(leads):.0f} h before failure")

    # --- plots ---
    imp = pd.Series(clf.feature_importances_, index=cols).sort_values().tail(12)
    imp.plot.barh(figsize=(7, 5), title="Top features (Random Forest)")
    plt.tight_layout(); plt.savefig("outputs/feature_importance.png", dpi=130); plt.close()

    eid = test_eng[0]
    g = test[test.engine_id == eid]
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(g.hour, g.dpf_pressure_drop, label="DPF pressure drop")
    ax[0].plot(g.hour, g.nox_ppm / 5, label="NOx / 5")
    ax[0].legend(); ax[0].set_title(f"Engine {eid}: sensors and predicted failure risk")
    ax[1].plot(g.hour, g.risk, color="crimson"); ax[1].axhline(0.5, ls="--", color="gray")
    ax[1].set_ylabel("P(fail within 48h)"); ax[1].set_xlabel("hour")
    plt.tight_layout(); plt.savefig("outputs/risk_timeline.png", dpi=130); plt.close()

    p, r, f1, _ = precision_recall_fscore_support(test["fails_soon"], pred, average="binary")
    pd.Series({"precision": p, "recall": r, "f1": f1, "roc_auc": auc,
               "isolation_forest_auc": iso_auc}).round(3).to_csv("outputs/metrics.csv", header=["value"])
    print("\nSaved outputs/metrics.csv, outputs/feature_importance.png, outputs/risk_timeline.png")


if __name__ == "__main__":
    main()
