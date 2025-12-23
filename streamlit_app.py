import streamlit as st

st.title("🎈 My new app")
st.write(
    "Let's start building! For help and inspiration, head over to [docs.streamlit.io](https://docs.streamlit.io/)."
)
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

# ================================
# OPTIONAL IMPORT (AMAN)
# ================================
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False

# ================================
# KONFIGURASI HALAMAN
# ================================
st.set_page_config(
    page_title="DDoS Detection App",
    layout="wide"
)

st.title("🚨 Aplikasi Deteksi Serangan DDoS")
st.caption("Random Forest & SVM | Streamlit Cloud Ready")

# ================================
# SIDEBAR - UPLOAD DATASET
# ================================
st.sidebar.header("📂 Upload Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload file CSV",
    type=["csv"]
)

# ================================
# LOAD DATA (AMAN)
# ================================
@st.cache_data
def load_data(file):
    if file is None:
        st.warning("⚠️ Dataset belum diupload")
        return None

    df = pd.read_csv(file)
    df = df.dropna()

    # Encoding label (standar CICDDoS)
    df["Label"] = df["Label"].replace({
        "BENIGN": 0,
        "DDoS": 1,
        "DDOS": 1
    })
    return df

df = load_data(uploaded_file)

if df is None:
    st.stop()

st.success(f"Dataset dimuat: {df.shape[0]} baris | {df.shape[1]} kolom")

# ================================
# PREVIEW DATA
# ================================
with st.expander("🔍 Preview Dataset"):
    st.dataframe(df.head())

# ================================
# SIDEBAR - KONFIGURASI MODEL
# ================================
st.sidebar.header("⚙️ Konfigurasi Model")
model_choice = st.sidebar.selectbox(
    "Pilih Model",
    ["Random Forest", "Support Vector Machine"]
)

threshold = st.sidebar.slider(
    "Threshold Klasifikasi",
    0.1, 0.9, 0.5, 0.1
)

# ================================
# PREPROCESSING
# ================================
X = df.drop("Label", axis=1)
y = df["Label"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# ================================
# TRAIN MODEL
# ================================
@st.cache_resource
def train_models(X_train, y_train):
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    svm = SVC(kernel="rbf", probability=True, random_state=42)
    svm.fit(X_train, y_train)

    return rf, svm

rf, svm = train_models(X_train, y_train)
model = rf if model_choice == "Random Forest" else svm

# ================================
# PREDIKSI
# ================================
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= threshold).astype(int)

# ================================
# METRIK
# ================================
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

st.subheader("📊 Metrik Evaluasi")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{acc:.3f}")
c2.metric("Precision", f"{prec:.3f}")
c3.metric("Recall", f"{rec:.3f}")
c4.metric("F1-score", f"{f1:.3f}")

# ================================
# CONFUSION MATRIX (AMAN)
# ================================
st.subheader("📉 Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
if SEABORN_AVAILABLE:
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
else:
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# ================================
# ROC CURVE
# ================================
st.subheader("📈 ROC Curve")
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots()
ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
ax.plot([0,1], [0,1], "k--")
ax.legend()
st.pyplot(fig)

# ================================
# FEATURE IMPORTANCE (RF)
# ================================
if model_choice == "Random Forest":
    st.subheader("🔍 Feature Importance (Top 10)")
    importances = model.feature_importances_
    idx = np.argsort(importances)[-10:]

    fig, ax = plt.subplots()
    ax.barh(range(len(idx)), importances[idx])
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels(X.columns[idx])
    st.pyplot(fig)

# ================================
# METRIK vs THRESHOLD
# ================================
st.subheader("📊 Metrik vs Threshold")

thresholds = [0.3, 0.5, 0.7]
metrics = {"accuracy":[], "precision":[], "recall":[], "f1":[]}

for t in thresholds:
    y_t = (y_prob >= t).astype(int)
    metrics["accuracy"].append(accuracy_score(y_test, y_t))
    metrics["precision"].append(precision_score(y_test, y_t))
    metrics["recall"].append(recall_score(y_test, y_t))
    metrics["f1"].append(f1_score(y_test, y_t))

fig, ax = plt.subplots()
ax.plot(thresholds, metrics["accuracy"], marker="o", label="Accuracy")
ax.plot(thresholds, metrics["precision"], marker="o", label="Precision")
ax.plot(thresholds, metrics["recall"], marker="o", label="Recall")
ax.plot(thresholds, metrics["f1"], marker="o", label="F1-score")
ax.legend()
st.pyplot(fig)
