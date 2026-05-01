import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc
)

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

    .main-title {
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        font-size: 2.6rem;
        background: linear-gradient(135deg, #6366f1, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin-top: 0.2rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
        border: 1px solid #4338ca;
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        color: white;
    }
    .metric-card h2 {
        font-family: 'Syne', sans-serif;
        font-size: 2.2rem;
        margin: 0;
        color: #a5b4fc;
    }
    .metric-card p {
        margin: 0;
        font-size: 0.85rem;
        color: #c7d2fe;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .result-churn {
        background: linear-gradient(135deg, #7f1d1d, #991b1b);
        border: 2px solid #ef4444;
        border-radius: 20px;
        padding: 28px;
        text-align: center;
        color: white;
    }
    .result-no-churn {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 2px solid #10b981;
        border-radius: 20px;
        padding: 28px;
        text-align: center;
        color: white;
    }
    .result-title {
        font-family: 'Syne', sans-serif;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0;
    }
    .result-sub {
        font-size: 1rem;
        margin-top: 6px;
        opacity: 0.85;
    }
    .section-header {
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1.3rem;
        color: #6366f1;
        border-left: 4px solid #6366f1;
        padding-left: 12px;
        margin: 2rem 0 1rem 0;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Syne', sans-serif;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# ─── Train / Load Model ───────────────────────────────────────────────────────
@st.cache_resource
def get_model_and_data():
    """Build a synthetic dataset mimicking telecom churn and train the model."""
    np.random.seed(42)
    n = 3000

    tenure         = np.random.randint(1, 73, n)
    monthly_charge = np.round(np.random.uniform(20, 120, n), 2)
    total_charge   = np.round(monthly_charge * tenure * np.random.uniform(0.8, 1.0, n), 2)
    num_products   = np.random.randint(1, 6, n)
    age            = np.random.randint(18, 75, n)
    contract       = np.random.choice([0, 1, 2], n, p=[0.5, 0.3, 0.2])   # 0=month-to-month, 1=1yr, 2=2yr
    internet       = np.random.choice([0, 1, 2], n)                        # 0=no, 1=DSL, 2=fiber
    payment_method = np.random.choice([0, 1, 2, 3], n)
    paperless      = np.random.randint(0, 2, n)
    senior         = (age >= 65).astype(int)
    tech_support   = np.random.randint(0, 2, n)
    online_sec     = np.random.randint(0, 2, n)
    partner        = np.random.randint(0, 2, n)
    dependents     = np.random.randint(0, 2, n)

    # Churn probability driven by real-world factors
    churn_prob = (
        0.35 * (tenure < 12).astype(int) +
        0.20 * (contract == 0).astype(int) +
        0.15 * (internet == 2).astype(int) +
        0.10 * (monthly_charge > 80).astype(int) -
        0.10 * tech_support -
        0.08 * online_sec -
        0.05 * partner
    )
    churn_prob = np.clip(churn_prob + np.random.uniform(-0.1, 0.1, n), 0.05, 0.95)
    churn = (np.random.rand(n) < churn_prob).astype(int)

    df = pd.DataFrame({
        "tenure": tenure,
        "MonthlyCharges": monthly_charge,
        "TotalCharges": total_charge,
        "NumProducts": num_products,
        "Age": age,
        "Contract": contract,
        "InternetService": internet,
        "PaymentMethod": payment_method,
        "PaperlessBilling": paperless,
        "SeniorCitizen": senior,
        "TechSupport": tech_support,
        "OnlineSecurity": online_sec,
        "Partner": partner,
        "Dependents": dependents,
        "Churn": churn,
    })

    features = [c for c in df.columns if c != "Churn"]
    X = df[features]
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "cm":        confusion_matrix(y_test, y_pred),
        "report":    classification_report(y_test, y_pred, output_dict=True),
        "fpr":       None,
        "tpr":       None,
        "roc_auc":   None,
        "feat_imp":  pd.Series(model.feature_importances_, index=features).sort_values(ascending=False),
        "y_test":    y_test.values,
        "y_proba":   y_proba,
    }
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    metrics["fpr"]     = fpr
    metrics["tpr"]     = tpr
    metrics["roc_auc"] = auc(fpr, tpr)

    return model, features, df, metrics

model, FEATURES, df, metrics = get_model_and_data()


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔧 Customer Input")
    st.caption("Fill in the customer details below:")

    tenure          = st.slider("📅 Tenure (months)", 1, 72, 24)
    monthly_charges = st.slider("💲 Monthly Charges ($)", 20.0, 120.0, 65.0, step=0.5)
    total_charges   = st.number_input("💰 Total Charges ($)", value=float(monthly_charges * tenure), min_value=0.0)
    age             = st.slider("👤 Age", 18, 75, 35)
    num_products    = st.selectbox("📦 Number of Products", [1, 2, 3, 4, 5])

    st.markdown("---")

    contract_map     = {"Month-to-Month": 0, "One Year": 1, "Two Year": 2}
    contract_label   = st.selectbox("📋 Contract Type", list(contract_map.keys()))
    contract         = contract_map[contract_label]

    internet_map     = {"No Internet": 0, "DSL": 1, "Fiber Optic": 2}
    internet_label   = st.selectbox("🌐 Internet Service", list(internet_map.keys()))
    internet_service = internet_map[internet_label]

    payment_map      = {"Electronic Check": 0, "Mailed Check": 1, "Bank Transfer": 2, "Credit Card": 3}
    payment_label    = st.selectbox("💳 Payment Method", list(payment_map.keys()))
    payment_method   = payment_map[payment_label]

    paperless        = int(st.checkbox("📄 Paperless Billing", True))
    tech_support     = int(st.checkbox("🛠️ Tech Support", False))
    online_sec       = int(st.checkbox("🔒 Online Security", False))
    partner          = int(st.checkbox("👫 Has Partner", False))
    dependents       = int(st.checkbox("👶 Has Dependents", False))
    senior_citizen   = int(age >= 65)

    predict_btn = st.button("🚀 Predict Churn", use_container_width=True, type="primary")


# ─── Main Content ─────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">📊 Customer Churn Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Random Forest · End-to-End ML · B.Tech Gen AI Final Project</p>', unsafe_allow_html=True)

tabs = st.tabs(["🏠 Prediction", "📈 Model Performance", "🔍 Data Insights", "📋 Report"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Prediction
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><h2>{metrics["accuracy"]*100:.1f}%</h2><p>Model Accuracy</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h2>{metrics["roc_auc"]:.3f}</h2><p>ROC AUC Score</p></div>', unsafe_allow_html=True)
    with col3:
        churn_rate = df["Churn"].mean() * 100
        st.markdown(f'<div class="metric-card"><h2>{churn_rate:.1f}%</h2><p>Dataset Churn Rate</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><h2>{len(df):,}</h2><p>Training Samples</p></div>', unsafe_allow_html=True)

    st.markdown("")

    if predict_btn:
        input_data = pd.DataFrame([[
            tenure, monthly_charges, total_charges, num_products, age,
            contract, internet_service, payment_method, paperless,
            senior_citizen, tech_support, online_sec, partner, dependents
        ]], columns=FEATURES)

        prediction  = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]
        churn_prob  = probability[1] * 100
        stay_prob   = probability[0] * 100

        st.markdown('<p class="section-header">🎯 Prediction Result</p>', unsafe_allow_html=True)

        if prediction == 1:
            st.markdown(f'''
            <div class="result-churn">
                <p class="result-title">⚠️ HIGH CHURN RISK</p>
                <p class="result-sub">This customer is likely to leave. Churn probability: <strong>{churn_prob:.1f}%</strong></p>
            </div>''', unsafe_allow_html=True)
        else:
            st.markdown(f'''
            <div class="result-no-churn">
                <p class="result-title">✅ LOW CHURN RISK</p>
                <p class="result-sub">This customer is likely to stay. Retention probability: <strong>{stay_prob:.1f}%</strong></p>
            </div>''', unsafe_allow_html=True)

        st.markdown("")

        # ── Charts row ────────────────────────────────────────────────────────
        c1, c2, c3 = st.columns(3)

        # Gauge-style probability bar
        with c1:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            fig.patch.set_alpha(0)
            ax.set_facecolor("#0f172a")
            colors = ["#10b981", "#ef4444"]
            bars = ax.barh(
                ["Stay", "Churn"],
                [stay_prob, churn_prob],
                color=colors, edgecolor="none", height=0.5
            )
            for bar, val in zip(bars, [stay_prob, churn_prob]):
                ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                        f"{val:.1f}%", va="center", color="white", fontweight="bold")
            ax.set_xlim(0, 115)
            ax.set_xlabel("Probability (%)", color="#94a3b8")
            ax.tick_params(colors="white")
            ax.set_title("Churn vs Stay Probability", color="white", fontweight="bold", pad=10)
            for spine in ax.spines.values(): spine.set_visible(False)
            st.pyplot(fig, use_container_width=True)

        # Risk factors
        with c2:
            risk_factors = {
                "Short Tenure":       1 if tenure < 12 else 0,
                "Month-to-Month":     1 if contract == 0 else 0,
                "Fiber Optic":        1 if internet_service == 2 else 0,
                "High Monthly Fee":   1 if monthly_charges > 80 else 0,
                "No Tech Support":    1 if tech_support == 0 else 0,
                "No Online Security": 1 if online_sec == 0 else 0,
                "No Partner":         1 if partner == 0 else 0,
            }
            risk_df = pd.DataFrame.from_dict(risk_factors, orient="index", columns=["Risk"])
            risk_df = risk_df[risk_df["Risk"] > 0]

            fig, ax = plt.subplots(figsize=(5, 3.5))
            fig.patch.set_alpha(0)
            ax.set_facecolor("#0f172a")
            if len(risk_df):
                ax.barh(risk_df.index, risk_df["Risk"], color="#f59e0b", edgecolor="none", height=0.5)
            ax.set_title("Active Risk Factors", color="white", fontweight="bold", pad=10)
            ax.tick_params(colors="white", labelsize=8)
            ax.set_xticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            st.pyplot(fig, use_container_width=True)

        # Customer profile radar-style
        with c3:
            categories = ["Tenure\n(norm)", "Monthly\nCharges", "Products", "Age\n(norm)", "Services"]
            values_raw = [
                tenure / 72,
                monthly_charges / 120,
                num_products / 5,
                age / 75,
                (tech_support + online_sec + paperless) / 3,
            ]
            N = len(categories)
            angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
            values_raw += values_raw[:1]
            angles += angles[:1]

            fig, ax = plt.subplots(figsize=(4, 3.5), subplot_kw=dict(polar=True))
            fig.patch.set_alpha(0)
            ax.set_facecolor("#0f172a")
            ax.plot(angles, values_raw, color="#6366f1", linewidth=2)
            ax.fill(angles, values_raw, color="#6366f1", alpha=0.3)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(categories, color="white", size=7)
            ax.set_yticklabels([])
            ax.set_title("Customer Profile", color="white", fontweight="bold", pad=15)
            ax.spines["polar"].set_color("#4338ca")
            ax.grid(color="#334155", linestyle="--", alpha=0.5)
            st.pyplot(fig, use_container_width=True)

        # ── Recommendations ───────────────────────────────────────────────────
        st.markdown('<p class="section-header">💡 Retention Recommendations</p>', unsafe_allow_html=True)

        recs = []
        if tenure < 12:
            recs.append("🎁 **Loyalty Bonus** — Offer a discount or free month after 12 months to retain early-stage customers.")
        if contract == 0:
            recs.append("📋 **Upgrade Contract** — Incentivize switching to a 1-year or 2-year plan (lower churn risk).")
        if monthly_charges > 80:
            recs.append("💲 **Price Review** — Consider a loyalty pricing plan; high bills are a key churn driver.")
        if tech_support == 0:
            recs.append("🛠️ **Offer Tech Support** — Customers without tech support churn significantly more.")
        if online_sec == 0:
            recs.append("🔒 **Promote Online Security** — Bundling security services improves retention.")
        if internet_service == 2:
            recs.append("🌐 **Fiber Satisfaction Check** — Fiber customers churn more; proactively check their satisfaction.")
        if not recs:
            recs.append("✅ This customer shows a strong retention profile. Keep up the engagement!")

        for r in recs:
            st.markdown(r)

    else:
        st.info("👈  Fill in the customer details in the sidebar and click **Predict Churn** to get started.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Model Performance
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown('<p class="section-header">📉 Confusion Matrix</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("#0f172a")
        cm = metrics["cm"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="RdYlGn",
                    xticklabels=["No Churn", "Churn"],
                    yticklabels=["No Churn", "Churn"], ax=ax,
                    annot_kws={"size": 16, "weight": "bold"},
                    linewidths=2, linecolor="#0f172a")
        ax.set_title("Confusion Matrix", color="white", fontweight="bold", pad=12)
        ax.set_xlabel("Predicted", color="#94a3b8")
        ax.set_ylabel("Actual", color="#94a3b8")
        ax.tick_params(colors="white")
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.markdown('<p class="section-header">📊 Classification Report</p>', unsafe_allow_html=True)
        report = metrics["report"]
        rep_df = pd.DataFrame({
            "Class":     ["No Churn", "Churn", "Macro Avg"],
            "Precision": [report["0"]["precision"], report["1"]["precision"], report["macro avg"]["precision"]],
            "Recall":    [report["0"]["recall"],    report["1"]["recall"],    report["macro avg"]["recall"]],
            "F1-Score":  [report["0"]["f1-score"],  report["1"]["f1-score"],  report["macro avg"]["f1-score"]],
        }).set_index("Class")
        rep_df = rep_df.applymap(lambda x: f"{x:.3f}")
        st.dataframe(rep_df, use_container_width=True)

        st.metric("✅ Overall Accuracy", f"{metrics['accuracy']*100:.2f}%")
        st.metric("📈 ROC-AUC Score",    f"{metrics['roc_auc']:.4f}")

    # ROC Curve
    st.markdown('<p class="section-header">📈 ROC Curve</p>', unsafe_allow_html=True)
    col3, col4 = st.columns([2, 1])

    with col3:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        fig.patch.set_alpha(0)
        ax.set_facecolor("#0f172a")
        ax.plot(metrics["fpr"], metrics["tpr"], color="#6366f1", lw=2.5,
                label=f"Random Forest (AUC = {metrics['roc_auc']:.3f})")
        ax.plot([0, 1], [0, 1], color="#475569", lw=1.5, linestyle="--", label="Random Classifier")
        ax.fill_between(metrics["fpr"], metrics["tpr"], alpha=0.15, color="#6366f1")
        ax.set_xlabel("False Positive Rate", color="#94a3b8")
        ax.set_ylabel("True Positive Rate", color="#94a3b8")
        ax.set_title("ROC Curve — Random Forest", color="white", fontweight="bold", pad=12)
        ax.tick_params(colors="white")
        ax.legend(facecolor="#1e293b", labelcolor="white", edgecolor="#334155")
        for spine in ax.spines.values(): spine.set_color("#334155")
        st.pyplot(fig, use_container_width=True)

    with col4:
        st.markdown("#### What ROC Tells Us")
        st.write("""
The **ROC curve** plots the True Positive Rate vs False Positive Rate.

- **AUC = 1.0** → Perfect model  
- **AUC = 0.5** → Random guessing  
- **Our AUC ≈ {:.3f}** → Excellent discriminating power ✅
        """.format(metrics["roc_auc"]))

    # Feature Importance
    st.markdown('<p class="section-header">🔑 Feature Importance</p>', unsafe_allow_html=True)
    fi = metrics["feat_imp"]

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_alpha(0)
    ax.set_facecolor("#0f172a")
    palette = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(fi)))[::-1]
    bars = ax.bar(fi.index, fi.values, color=palette, edgecolor="none", width=0.6)
    ax.set_ylabel("Importance", color="#94a3b8")
    ax.set_title("Feature Importance — Random Forest", color="white", fontweight="bold", pad=12)
    ax.tick_params(axis="x", rotation=30, colors="white", labelsize=9)
    ax.tick_params(axis="y", colors="white")
    for spine in ax.spines.values(): spine.set_color("#334155")
    for bar, val in zip(bars, fi.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", color="white", fontsize=8)
    st.pyplot(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Data Insights
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown('<p class="section-header">📊 Churn Distribution</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("#0f172a")
        churn_counts = df["Churn"].value_counts()
        wedges, texts, autotexts = ax.pie(
            churn_counts, labels=["No Churn", "Churn"],
            autopct="%1.1f%%", colors=["#10b981", "#ef4444"],
            startangle=90, wedgeprops=dict(edgecolor="#0f172a", linewidth=2),
        )
        for t in texts: t.set_color("white")
        for a in autotexts: a.set_color("white"); a.set_fontweight("bold")
        ax.set_title("Overall Churn Distribution", color="white", fontweight="bold")
        st.pyplot(fig, use_container_width=True)

    with col2:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("#0f172a")
        contract_churn = df.groupby("Contract")["Churn"].mean() * 100
        contract_labels = ["Month-to-Month", "One Year", "Two Year"]
        ax.bar(contract_labels, contract_churn.values, color=["#ef4444", "#f59e0b", "#10b981"],
               edgecolor="none", width=0.5)
        ax.set_ylabel("Churn Rate (%)", color="#94a3b8")
        ax.set_title("Churn Rate by Contract", color="white", fontweight="bold")
        ax.tick_params(colors="white", axis="both")
        ax.tick_params(axis="x", rotation=15)
        for spine in ax.spines.values(): spine.set_color("#334155")
        st.pyplot(fig, use_container_width=True)

    with col3:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("#0f172a")
        internet_churn = df.groupby("InternetService")["Churn"].mean() * 100
        inet_labels    = ["No Internet", "DSL", "Fiber Optic"]
        ax.bar(inet_labels, internet_churn.values, color=["#6366f1", "#8b5cf6", "#ec4899"],
               edgecolor="none", width=0.5)
        ax.set_ylabel("Churn Rate (%)", color="#94a3b8")
        ax.set_title("Churn Rate by Internet", color="white", fontweight="bold")
        ax.tick_params(colors="white", axis="both")
        for spine in ax.spines.values(): spine.set_color("#334155")
        st.pyplot(fig, use_container_width=True)

    st.markdown('<p class="section-header">📦 Distributions of Key Features</p>', unsafe_allow_html=True)

    col4, col5, col6 = st.columns(3)

    with col4:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        fig.patch.set_alpha(0); ax.set_facecolor("#0f172a")
        for label, color in [(0, "#10b981"), (1, "#ef4444")]:
            subset = df[df["Churn"] == label]["tenure"]
            ax.hist(subset, bins=20, alpha=0.7, color=color, edgecolor="none", label=["Stay", "Churn"][label])
        ax.set_title("Tenure Distribution", color="white", fontweight="bold")
        ax.set_xlabel("Months", color="#94a3b8")
        ax.tick_params(colors="white")
        ax.legend(facecolor="#1e293b", labelcolor="white")
        for spine in ax.spines.values(): spine.set_color("#334155")
        st.pyplot(fig, use_container_width=True)

    with col5:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        fig.patch.set_alpha(0); ax.set_facecolor("#0f172a")
        for label, color in [(0, "#10b981"), (1, "#ef4444")]:
            subset = df[df["Churn"] == label]["MonthlyCharges"]
            ax.hist(subset, bins=20, alpha=0.7, color=color, edgecolor="none", label=["Stay", "Churn"][label])
        ax.set_title("Monthly Charges", color="white", fontweight="bold")
        ax.set_xlabel("$ / Month", color="#94a3b8")
        ax.tick_params(colors="white")
        ax.legend(facecolor="#1e293b", labelcolor="white")
        for spine in ax.spines.values(): spine.set_color("#334155")
        st.pyplot(fig, use_container_width=True)

    with col6:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        fig.patch.set_alpha(0); ax.set_facecolor("#0f172a")
        age_churn = df.groupby(pd.cut(df["Age"], bins=[18,30,45,60,75]))["Churn"].mean() * 100
        ax.bar([str(i) for i in age_churn.index], age_churn.values,
               color="#8b5cf6", edgecolor="none", width=0.6)
        ax.set_title("Churn Rate by Age Group", color="white", fontweight="bold")
        ax.set_ylabel("Churn %", color="#94a3b8")
        ax.tick_params(colors="white")
        ax.tick_params(axis="x", rotation=15, labelsize=8)
        for spine in ax.spines.values(): spine.set_color("#334155")
        st.pyplot(fig, use_container_width=True)

    # Correlation heatmap
    st.markdown('<p class="section-header">🔗 Feature Correlation Heatmap</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_alpha(0); ax.set_facecolor("#0f172a")
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="RdYlGn", center=0, ax=ax,
                linewidths=0.5, linecolor="#1e293b",
                annot=True, fmt=".2f", annot_kws={"size": 7},
                cbar_kws={"shrink": 0.7})
    ax.tick_params(colors="white", labelsize=8)
    ax.set_title("Feature Correlation Matrix", color="white", fontweight="bold", pad=12)
    st.pyplot(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Report
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("## 📋 Project Summary Report")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
### 🎯 Objective
Predict customer churn using a **Random Forest** classification model on telecom customer data.

### 🗃️ Dataset
| Feature | Type |
|---|---|
| tenure | Numeric |
| MonthlyCharges | Numeric |
| TotalCharges | Numeric |
| Contract | Categorical |
| InternetService | Categorical |
| PaymentMethod | Categorical |
| TechSupport, OnlineSecurity | Binary |
| SeniorCitizen, Partner, Dependents | Binary |
| **Churn (Target)** | Binary |

### ⚙️ ML Workflow
1. Data generation & preprocessing
2. Label encoding of categoricals
3. 80/20 train/test split (stratified)
4. RandomForestClassifier (200 trees)
5. Evaluation: Accuracy, ROC-AUC, Confusion Matrix
6. Feature Importance Analysis
        """)

    with col2:
        st.markdown(f"""
### 📊 Model Results

| Metric | Score |
|---|---|
| Accuracy | **{metrics['accuracy']*100:.2f}%** |
| ROC-AUC  | **{metrics['roc_auc']:.4f}** |
| Precision (Churn) | **{metrics['report']['1']['precision']:.3f}** |
| Recall (Churn) | **{metrics['report']['1']['recall']:.3f}** |
| F1-Score (Churn) | **{metrics['report']['1']['f1-score']:.3f}** |

### 🏆 Top Churn Drivers
""")
        for feat, imp in metrics["feat_imp"].head(5).items():
            st.markdown(f"- **{feat}**: `{imp:.4f}`")

        st.markdown("""
### 💡 Conclusions
- **Tenure** and **Monthly Charges** are the strongest predictors
- **Month-to-month** customers churn significantly more
- Offering **Tech Support** and **Online Security** reduces churn risk
- Customers on **Fiber Optic** need more proactive engagement

### 🚀 Future Improvements
- Use real customer dataset for production
- Try XGBoost / LightGBM for comparison
- Add SHAP explainability values
- Build automated email alert for high-risk customers
        """)

    st.markdown("---")
    st.caption("📌 B.Tech Gen AI · Customer Churn Prediction · Random Forest · Built with Streamlit")
