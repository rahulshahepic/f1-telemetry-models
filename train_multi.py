"""Train driver-fingerprint models on lap_features_multi.csv.

(1) All-driver fingerprint: all features, and inputs-only (pedals+gears,
    speed/RPM dropped so car performance cannot leak in). Stratified CV,
    plus honest leave-one-session-out (LOSO) by session_key.
(2) Teammate-only binary models: per team, the two drivers with most laps,
    kept only if each has >= 8 laps in the combined data. Inputs-only,
    because teammates share the car - that is the point of the exercise.

Caveats baked into the output: pooling spans 2025+2026, so some teams
changed roster/identity across the pooled sessions (pair names are always
reported explicitly), and random CV mixes circuits between train/test -
LOSO is the stricter number.
"""
import json
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_score

OUT = Path(__file__).parent
df = pd.read_csv(OUT / "lap_features_multi.csv")
sessions_info = json.loads((OUT / "cache" / "sessions_pulled.json").read_text())

NON_FEAT = ("driver", "team", "lap", "lap_time", "n_samples", "session_key", "year", "circuit", "session")
feat = [c for c in df.columns if c not in NON_FEAT]
input_feat = [c for c in feat if not c.startswith(("speed", "rpm"))]

def rf():
    return RandomForestClassifier(300, random_state=7, n_jobs=-1)

def cv_score(X, y, groups=None):
    if groups is not None:
        logo = LeaveOneGroupOut()
        return cross_val_score(rf(), X, y, cv=logo, groups=groups).mean()
    k = min(5, int(y.value_counts().min()))
    cv = StratifiedKFold(k, shuffle=True, random_state=7)
    return cross_val_score(rf(), X, y, cv=cv).mean()

results = {"data": {
    "laps_total": int(len(df)),
    "sessions": sessions_info,
    "telemetry_samples_total": int(sum(s.get("telemetry_samples_total", 0) for s in sessions_info)),
    "drivers_total": int(df["driver"].nunique()),
    "laps_per_session": {s: int(n) for s, n in df.groupby("session").size().items()},
    "laps_per_driver": {d: int(n) for d, n in df.groupby("driver").size().sort_values(ascending=False).items()},
}}

# (1) All-driver, classes with >=3 laps (same threshold as the single-session run)
counts = df["driver"].value_counts()
keep = counts[counts >= 3].index
d = df[df["driver"].isin(keep)]
X, y = d[feat].fillna(0), d["driver"]
res_all = {
    "classes": int(y.nunique()), "laps": int(len(d)), "chance": round(1 / y.nunique(), 3),
    "all_features_cv": round(float(cv_score(X, y)), 3),
    "inputs_only_cv": round(float(cv_score(d[input_feat].fillna(0), y)), 3),
    "all_features_loso_by_session": round(float(cv_score(X, y, groups=d["session_key"])), 3),
    "inputs_only_loso_by_session": round(float(cv_score(d[input_feat].fillna(0), y, groups=d["session_key"])), 3),
}
results["all_driver"] = res_all

# (2) Teammate-only binary models
teammate = {}
for team, grp in df.groupby("team"):
    vc = grp["driver"].value_counts()
    vc = vc[vc >= 8]
    if len(vc) < 2:
        continue
    pair = list(vc.index[:2])
    sub = grp[grp["driver"].isin(pair)]
    yy = sub["driver"]
    acc = cv_score(sub[input_feat].fillna(0), yy)
    acc_all = cv_score(sub[feat].fillna(0), yy)
    teammate[team] = {"pair": pair, "laps_per_driver": {p: int((yy == p).sum()) for p in pair},
                      "laps": int(len(sub)), "chance": 0.5,
                      "inputs_only_accuracy": round(float(acc), 3),
                      "all_features_accuracy": round(float(acc_all), 3)}
results["teammate_only_inputs"] = teammate
if teammate:
    results["teammate_summary"] = {
        "teams_qualifying": len(teammate),
        "mean_inputs_only_accuracy": round(float(pd.Series([v["inputs_only_accuracy"] for v in teammate.values()]).mean()), 3),
    }

(OUT / "results_multi.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
