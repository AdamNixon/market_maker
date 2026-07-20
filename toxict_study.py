import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

raw_data = []
for n in range(1, 21):
    fills = pd.read_csv(f"data/toxicity_v2_{n}.csv")
    fills["split"] = "train"
    raw_data.append(fills)

for n in range(21, 31):
    fills = pd.read_csv(f"data/toxicity_v2_{n}.csv")
    fills["split"] = "val"
    raw_data.append(fills)
fills = pd.concat(raw_data, ignore_index=True)

features = [
    "inventory_at_fill",
    "spread_at_fill",
    "order_flow_imbalance_at_fill",
    "execution_signal_at_fill",
    "regime",
    "qty",
    "side",
]

target = "realized_pnl_5"

df = fills.dropna(subset=features + [target]).copy()

numeric_features = [
    "inventory_at_fill",
    "spread_at_fill",
    "order_flow_imbalance_at_fill",
    "execution_signal_at_fill",
    "qty",
]

categorical_features = ["regime", "side"]

preprocess = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

train = df[df["split"] == "train"]
val = df[df["split"] == "val"]

X_train = train[features]
y_train = train[target]

X_val = val[features]
y_val = val[target]

model = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", Ridge(alpha=1.0)),
    ]
)

model.fit(X_train, y_train)

pred = model.predict(X_val)

print("MSE:", mean_squared_error(y_val, pred))
print("R2:", r2_score(y_val, pred))

df["is_toxic_5"] = df["realized_pnl_5"] < 0

train = df[df["split"] == "train"]
val = df[df["split"] == "val"]

clf = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", LogisticRegression(max_iter=1000)),
    ]
)

clf.fit(train[features], train["is_toxic_5"])

prob_toxic = clf.predict_proba(val[features])[:, 1]

print("AUC:", roc_auc_score(val["is_toxic_5"], prob_toxic))

clf = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=100,
            random_state=42,
            n_jobs=-1,
        )),
    ]
)

clf.fit(train[features], train["is_toxic_5"])
prob_toxic = clf.predict_proba(val[features])[:, 1]

print("RF AUC:", roc_auc_score(val["is_toxic_5"], prob_toxic))

clf = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("model", GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        )),
    ]
)

clf.fit(train[features], train["is_toxic_5"])
prob_toxic = clf.predict_proba(val[features])[:, 1]

print("GB AUC:", roc_auc_score(val["is_toxic_5"], prob_toxic))