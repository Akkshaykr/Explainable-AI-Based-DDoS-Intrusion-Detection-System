import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import shap
from streamlit_shap import st_shap
import sys
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
# ---------------- PAGE CONFIG (MUST BE FIRST) ----------------
st.set_page_config(page_title="DDoS Attack Analysis", layout="wide")

print(sys.executable)

# -------- FRIENDLY FEATURE NAMES FOR XAI TEXT --------
FRIENDLY_FEATURE_NAMES = {
    "rate": "Packet rate",
    "ct_srv_src": "Source IP diversity",
    "sbytes": "Source bytes",
    "dbytes": "Destination bytes",
    "dur": "Flow duration",
    "spkts": "Source packet count",
    "dpkts": "Destination packet count",
    "sjit": "Source jitter",
    "djit": "Destination jitter",
    "sload": "Source load",
    "dload": "Destination load",
}

# -------- ROBUST NUMERIC CLEANER --------
def clean_numeric_strings(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.extract(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")[0]
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

# ---------------- LOGIN ----------------
def login_page():
    st.subheader("🔐 Security Team Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "pavai123":
            st.session_state["logged_in"] = True
            st.rerun()
        else:
            st.error("Invalid credentials")

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    login_page()
    st.stop()

# ---------------- TITLE ----------------
st.title("🛡️ Explainable AI for DDoS Attack Analysis")

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_assets():
    dt = joblib.load("decision_tree_model.joblib")
    mlp = joblib.load("unsw_mlp_model.joblib")
    transformer = joblib.load("column_transformer.joblib")

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model("unsw_xgboost_model.json")

    return dt, mlp, xgb_model, transformer

# ---------------- MITIGATION ----------------
def suggest_mitigation(attack_type):
    recommendations = {
        "DoS": "🛡️ Enable rate limiting and filter ICMP traffic.",
        "Application Layer DDoS": "🛡️ Deploy WAF and throttle HTTP requests.",
        "Volumetric DDoS": "🛡️ Enable traffic scrubbing and ISP-level filtering.",
        "Protocol-based DDoS": "🛡️ Harden protocol configurations and firewall rules.",
        "Normal": "✅ Traffic is safe. No action required.",
    }
    return recommendations.get(attack_type, "🛡️ Alert security team for investigation.")

# ---------------- ATTACK TYPE CLASSIFIER ----------------
def classify_attack_type(row):
    if row.get("ct_srv_src", 0) > 100:
        return "Application Layer DDoS", 0.92
    elif row.get("rate", 0) > 1000:
        return "Volumetric DDoS", 0.90
    else:
        return "Protocol-based DDoS", 0.88

# ---------------- MAIN APP ----------------
try:
    dt_model, mlp_model, xgb_model, col_trans = load_assets()

    st.sidebar.header("Settings")
    model_choice = st.sidebar.selectbox(
        "Choose AI Model", ("XGBoost", "Decision Tree", "Neural Network")
    )

    active_model = (
        xgb_model if model_choice == "XGBoost"
        else dt_model if model_choice == "Decision Tree"
        else mlp_model
    )

    uploaded_file = st.sidebar.file_uploader(
        "Upload Traffic CSV (UNSW-NB15 format)", type="csv"
    )

    if uploaded_file is None:
        st.info("👋 Upload a network traffic CSV file to begin analysis.")
        st.stop()

    raw_data = pd.read_csv(uploaded_file)

    st.subheader("📄 Uploaded Data Preview")
    st.dataframe(raw_data.head())

    # -------- PREPROCESS --------
    features = raw_data.drop(columns=["label", "attack_cat"], errors="ignore")

    expected_cols = col_trans.feature_names_in_
    missing_cols = set(expected_cols) - set(features.columns)

    if missing_cols:
        st.error(f"❌ Missing required columns: {missing_cols}")
        st.stop()

    features = clean_numeric_strings(features[expected_cols].copy())

    if features.isnull().any().any():
        st.error("❌ CSV contains invalid numeric values after cleaning.")
        st.stop()

    transformed = col_trans.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = transformed.astype(np.float64)

    # -------- PREDICTION --------
    prob = active_model.predict_proba(transformed)[0]
    label = int(np.argmax(prob))
    confidence = np.max(prob) * 100

    st.subheader("📊 DDoS Attack Detection")
    st.success("Traffic Status: DDoS Detected" if label == 1 else "Traffic Status: Normal Traffic")
    st.info(f"Prediction Confidence: {confidence:.2f}%")

    attack_type = "Normal"
    if label == 1:
        attack_type, attack_conf = classify_attack_type(raw_data.iloc[0])
        st.subheader("🚨 DDoS Attack Type Classification")
        st.warning(f"Attack Type: {attack_type}")
        st.info(f"Confidence: {attack_conf*100:.0f}%")

    # ---------------- MODEL EVALUATION ----------------
    if "label" in raw_data.columns:

        st.divider()
        st.subheader("📈 Model Evaluation")

        y_true = raw_data["label"].values
        y_pred = active_model.predict(transformed)

        # Metrics
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{acc*100:.2f}%")
        col2.metric("Precision", f"{prec*100:.2f}%")
        col3.metric("Recall", f"{rec*100:.2f}%")
        col4.metric("F1 Score", f"{f1*100:.2f}%")

        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)

        fig_cm, ax_cm = plt.subplots()
        ax_cm.imshow(cm)
        ax_cm.set_title("Confusion Matrix")
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax_cm.text(j, i, cm[i, j], ha="center", va="center")

        st.pyplot(fig_cm)

    else:
        st.warning("⚠️ No 'label' column found. Metrics cannot be calculated.")

    # -------- XAI --------
    st.divider()
    st.subheader("🔍 Explainable AI Analysis")

    if st.button("Generate XAI Explanation (SHAP)"):

        feature_names = col_trans.get_feature_names_out()
        X_shap = transformed[:10]

        # ==============================
        # XGBOOST (NO SHAP)
        # ==============================
        if model_choice == "XGBoost":

            importances = active_model.feature_importances_
            indices = np.argsort(importances)[::-1][:10]

            sorted_features = feature_names[indices]
            sorted_importances = importances[indices]

            fig, ax = plt.subplots()
            ax.barh(sorted_features[::-1], sorted_importances[::-1])
            ax.set_xlabel("Feature Importance")
            ax.set_title("Top 10 Feature Importance (XGBoost)")
            st.pyplot(fig)

            st.markdown("## 🧠 IMPORTANT FEATURES")
            for i in indices[:3]:
                fname = FRIENDLY_FEATURE_NAMES.get(
                    feature_names[i], feature_names[i]
                )
                percent = importances[i] * 100
                st.markdown(f"- **{fname}** – {percent:.0f}%")

        # ==============================
        # DECISION TREE
        # ==============================
        elif model_choice == "Decision Tree":

        # ==============================
        # SHAP EXPLANATION
        # ==============================
            explainer = shap.TreeExplainer(active_model)
            shap_values = explainer.shap_values(X_shap)

            shap_used = shap_values[1] if isinstance(shap_values, list) else shap_values

            st_shap(
                shap.summary_plot(
                    shap_used,
                    X_shap,
                    feature_names=feature_names,
                    show=False,
                )
            )

            # ==============================
            # BUILT-IN FEATURE IMPORTANCE
            # ==============================
            importances = active_model.feature_importances_
            indices = np.argsort(importances)[::-1][:10]

            st.markdown("## 🧠 IMPORTANT FEATURES")

            for i in indices[:3]:
                fname = FRIENDLY_FEATURE_NAMES.get(
                    feature_names[i], feature_names[i]
                )
                percent = importances[i] * 100
                st.markdown(f"- **{fname}** – {percent:.0f}%")

        # ==============================
        # NEURAL NETWORK
        # ==============================
        else:

            background = shap.sample(transformed, min(50, len(transformed)))
            explainer = shap.KernelExplainer(
                active_model.predict_proba,
                background
            )

            shap_values = explainer.shap_values(X_shap)
            shap_used = shap_values[1] if isinstance(shap_values, list) else shap_values

            if len(shap_used.shape) == 3:
                shap_used = shap_used[:, :, 1]

            if shap_used.shape[0] != X_shap.shape[0]:
                st.error(
                    f"❌ SHAP sample mismatch:\n"
                    f"SHAP={shap_used.shape}, DATA={X_shap.shape}"
                )
                st.stop()

            st_shap(
                shap.summary_plot(
                    shap_used,
                    X_shap,
                    feature_names=feature_names,
                    show=False,
                )
            )

            mean_shap = np.abs(shap_used).mean(axis=0)
            top_idx = np.argsort(mean_shap)[-3:][::-1]
            total = mean_shap.sum()

            st.markdown("## 🧠 EXPLAINABLE AI ANALYSIS")
            for i in top_idx:
                fname = FRIENDLY_FEATURE_NAMES.get(
                    feature_names[i], feature_names[i]
                )
                percent = (mean_shap[i] / total) * 100
                st.markdown(f"- **{fname}** – {percent:.0f}%")

    # -------- MITIGATION --------
    st.divider()
    st.subheader("🛠️ Mitigation Recommendation")
    st.success(suggest_mitigation("Normal") if label == 0 else suggest_mitigation(attack_type))

except Exception as e:
    st.error(f"❌ Error: {e}")
    st.info("Ensure all .joblib and .json model files are present.")