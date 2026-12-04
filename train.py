"""Generate simulated dataset, train (1) diagnosis model and (2) failure PREDICTION model,
evaluate both on UNSEEN simulation runs."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from core import *

rows, seed = [], 0
for sc in SCENARIOS:
    for _ in range(60):
        run_episode(seed, sc, False, None, rows); seed += 1
df = pd.DataFrame(rows, columns=FEATS + ["label", "episode", "step"])

# ---- prediction target: "a failure starts within the next HORIZON steps (or is already happening)" ----
first_fail = df[df.label > 0].groupby("episode").step.min()      # first step where the failure really hits
df["fail_step"] = df.episode.map(first_fail)
df["risk"] = (df.fail_step.notna() & (df.step >= df.fail_step - HORIZON)).astype(int)
df.to_csv("data/dataset.csv", index=False)
print(f"Dataset: {len(df)} records, {df.episode.nunique()} episodes\n", df.label.map(dict(enumerate(LABELS))).value_counts())

# split by complete episodes (maps/runs), never by neighbouring records
tr, te = next(GroupShuffleSplit(1, test_size=0.25, random_state=42).split(df, groups=df.episode))
Xtr, Xte = df.iloc[tr][FEATS], df.iloc[te][FEATS]

# ================= 1) DIAGNOSIS MODEL (what is failing now) =================
ytr, yte = df.iloc[tr].label, df.iloc[te].label
rf = RandomForestClassifier(200, class_weight="balanced", random_state=42).fit(Xtr, ytr)
pred = rf.predict(Xte)
print("\n[DIAGNOSIS] Classification accuracy:", round(accuracy_score(yte, pred), 3))
print("[DIAGNOSIS] Failure DETECTION accuracy (normal vs failure):", round(accuracy_score(yte > 0, pred > 0), 3))
print(classification_report(yte, pred, labels=range(5), target_names=LABELS, zero_division=0))
cm = confusion_matrix(yte, pred, labels=range(5)); pd.DataFrame(cm, LABELS, LABELS).to_csv("results/confusion_matrix.csv")
fig, ax = plt.subplots(figsize=(6, 5)); ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(5), LABELS, rotation=45, ha="right"); ax.set_yticks(range(5), LABELS)
for i in range(5):
    for j in range(5): ax.text(j, i, cm[i, j], ha="center", va="center")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=120)
print(pd.Series(rf.feature_importances_, FEATS).sort_values(ascending=False).round(3))
joblib.dump(rf, MODEL_PATH); print("Saved", MODEL_PATH)

# ================= 2) PREDICTION MODEL (will a failure hit soon?) =================
# Honest setup: only rows where the robot currently looks NORMAL (label 0). The question is "will it fail soon?",
# not "is it failing?" (that is the diagnosis model's job).
tr_n, te_n = df.iloc[tr][df.iloc[tr].label == 0], df.iloc[te][df.iloc[te].label == 0]
rk = RandomForestClassifier(200, class_weight="balanced", random_state=42).fit(tr_n[FEATS], tr_n.risk)
te_df = te_n.copy(); te_df["p"] = rk.predict_proba(te_n[FEATS])[:, list(rk.classes_).index(1)]
te_df["alarm"] = te_df.p >= RISK_T
print("\n[PREDICTION] Risk classification (threshold %.1f):" % RISK_T)
print(classification_report(te_df.risk, te_df.alarm.astype(int), target_names=["safe", "at risk"], zero_division=0))

# Lead time: on unseen failure episodes, how many steps BEFORE the failure did the first alarm come?
first_row = df.groupby("episode").step.min()
leads, warned, eligible = [], 0, 0
for ep, g in te_df.groupby("episode"):
    f = g.fail_step.iloc[0]
    if pd.isna(f) or f <= first_row[ep]:        # not a failure run, or failure hit before the sensor window filled
        continue
    eligible += 1
    pre = g[(g.step < f) & g.alarm]
    if len(pre): warned += 1; leads.append(f - pre.step.min())
normal = te_df[te_df.fail_step.isna()]
far = float(normal.alarm.mean()) if len(normal) else 0.0
print(f"[PREDICTION] Failure runs warned BEFORE the failure hit: {warned}/{eligible} ({warned / max(eligible, 1):.0%})")
print(f"[PREDICTION] Average warning lead time: {sum(leads) / max(len(leads), 1):.1f} steps")
print(f"[PREDICTION] False alarm rate on failure-free runs: {far:.1%}")
print(pd.Series(rk.feature_importances_, FEATS).sort_values(ascending=False).round(3))
joblib.dump(rk, RISK_PATH); print("Saved", RISK_PATH)
