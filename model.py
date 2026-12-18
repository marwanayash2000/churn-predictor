"""Model logic for the churn app: training, prediction and retention advice.

Same data preparation as Churn_Prediction_Project.ipynb:
drop duplicates -> fill missing -> one-hot encode -> 80/20 split.
Model: Random Forest. A customer is flagged as leaving when the predicted
churn probability is >= THRESHOLD. 0.32 was chosen for higher accuracy
(~73%) while still catching about a third of leavers. Lower it to catch
more leavers (accuracy drops); raise it for accuracy (catches fewer).
"""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).with_name("Ecommerce_Customer_Dataset.csv")
TARGET = "Churn"
DROP = ["Customer_ID"]
THRESHOLD = 0.32


def _load():
    df = pd.read_csv(DATA_PATH).drop_duplicates()
    for col in df.columns:
        if df[col].isna().any():
            if df[col].dtype.kind in "if":
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    return df


def _build_meta(X):
    """Describe each input field so the app can build a matching widget."""
    meta = {}
    for col in X.columns:
        s = X[col]
        if s.dtype.kind in "iu":
            meta[col] = {"type": "int", "min": int(s.min()), "max": int(s.max()),
                         "default": int(s.median())}
        elif s.dtype.kind == "f":
            meta[col] = {"type": "float", "min": float(s.min()), "max": float(s.max()),
                         "default": float(round(s.median(), 2))}
        else:
            options = sorted(s.astype(str).unique().tolist())
            meta[col] = {"type": "choice", "options": options,
                         "default": str(s.mode()[0])}
    return meta


def _encode(X, columns=None):
    if columns is None:
        return pd.get_dummies(X, drop_first=True, dtype=int)
    # For new rows: encode every category, then keep only the training columns
    return pd.get_dummies(X, dtype=int).reindex(columns=columns, fill_value=0)


def train():
    df = _load()
    y = df[TARGET]
    X = df.drop(columns=[TARGET] + DROP)
    X_enc = _encode(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_enc, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                   n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    pred = (_churn_proba(model, X_test) >= THRESHOLD).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1-score": f1_score(y_test, pred),
    }
    importance = (pd.Series(model.feature_importances_, index=X_enc.columns)
                  .sort_values(ascending=False))

    return {
        "model": model,
        "columns": list(X_enc.columns),
        "meta": _build_meta(X),
        "metrics": metrics,
        "importance": importance,
        "churn_rate": float(y.mean()),
        "threshold": THRESHOLD,
    }


def _churn_proba(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def predict(bundle, inputs):
    """Return (label, probability_of_leaving) for one customer dict."""
    row = pd.DataFrame([inputs])
    X = _encode(row, bundle["columns"])
    prob = float(_churn_proba(bundle["model"], X)[0])
    label = int(prob >= bundle["threshold"])
    return label, prob


def advice(inputs):
    """Simple rule-based retention suggestions."""
    tips = []
    if inputs.get("Days_Since_Last_Order", 0) > 180:
        tips.append("Inactive for a long time: send a 'we miss you' offer or personalised discount.")
    if inputs.get("Customer_Rating", 5) <= 2:
        tips.append("Low rating: have customer service reach out to resolve their issues.")
    if inputs.get("Customer_Complaints", 0) >= 3:
        tips.append("Several complaints: review their past tickets and offer a goodwill gesture.")
    if inputs.get("Membership") == "Regular":
        tips.append("Regular member: invite them to try Silver membership with a free trial.")
    if inputs.get("Campaign_Response", 1) == 0:
        tips.append("Ignores campaigns: try a different channel (SMS / app push) or new content.")
    if inputs.get("Cart_Abandonment_Rate", 0) > 60:
        tips.append("High cart abandonment: send cart reminders or offer free shipping.")
    if inputs.get("Return_Orders", 0) >= 3:
        tips.append("Many returns: check product fit / quality issues and improve descriptions.")
    if inputs.get("Delivery_Time_Days", 0) > 5:
        tips.append("Slow deliveries: offer faster shipping on their next order.")
    if not tips:
        tips.append("No major risk signals: keep engaging with loyalty rewards and regular updates.")
    return tips
