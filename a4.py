# ============================================================
# PROJEK AKHIR MACHINE LEARNING
# Peran       : Klasifikasi
# Dataset     : Upload CSV (Lingkungan / Kesehatan)
# Algoritma   : 5 Algoritma Klasifikasi
# Implementasi: Streamlit + GitHub
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ----------------------- PAGE CONFIG -----------------------
st.set_page_config(
    page_title="Projek Akhir ML - Klasifikasi",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Projek Akhir Machine Learning")
st.caption("Klasifikasi | Upload Dataset CSV")
st.divider()

# ----------------------- SIDEBAR ---------------------------
st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload dataset (.csv)",
    type=["csv"]
)

target_column = st.sidebar.text_input(
    "Nama kolom target (label)",
    help="Contoh: Flood_Label atau cardio"
)

test_size = st.sidebar.slider("Test Size (%)", 10, 40, 20) / 100
max_depth = st.sidebar.slider("Max Depth (Tree)", 2, 15, 5)
n_estimators = st.sidebar.slider("n_estimators (RF/AdaBoost)", 50, 300, 100, step=50)

# ----------------------- LOAD DATA -------------------------
if uploaded_file is None:
    st.info("⬅️ Silakan upload dataset CSV di sidebar")
    st.stop()

df = pd.read_csv(uploaded_file)

st.subheader("📄 Preview Dataset")
st.dataframe(df.head(), use_container_width=True)

if target_column == "" or target_column not in df.columns:
    st.warning("⚠️ Masukkan nama kolom target yang benar")
    st.stop()

X = df.drop(columns=[target_column])
y = df[target_column]

st.subheader("📌 Informasi Dataset")
st.write("Kolom Target:", target_column)
st.write("Jumlah Kelas:", y.nunique())

# ----------------------- PREPROCESSING ---------------------
num_cols = X.select_dtypes(include=[np.number]).columns
cat_cols = [c for c in X.columns if c not in num_cols]

preprocess = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

# ----------------------- MODELS ----------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=300),
    "Decision Tree": DecisionTreeClassifier(max_depth=max_depth, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=n_estimators, random_state=42
    ),
    "AdaBoost": AdaBoostClassifier(
        n_estimators=n_estimators, random_state=42
    ),
    "C5.0": DecisionTreeClassifier(
        criterion="entropy",
        max_depth=max_depth,
        random_state=42
    )
}

# ----------------------- SPLIT DATA ------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=test_size,
    random_state=42,
    stratify=y if y.nunique() == 2 else None
)

# ----------------------- TRAIN & COMPARE -------------------
st.subheader("🔍 Perbandingan 5 Algoritma")

results = []

for name, clf in models.items():
    pipe = Pipeline([
        ("preprocess", preprocess),
        ("model", clf)
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    results.append({
        "Algoritma": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="binary"),
        "Recall": recall_score(y_test, y_pred, average="binary"),
        "F1-Score": f1_score(y_test, y_pred, average="binary")
    })

results_df = pd.DataFrame(results)
st.dataframe(results_df, use_container_width=True)

# ----------------------- PILIH MODEL TERBAIK ----------------
best_model_name = results_df.sort_values(
    by="F1-Score", ascending=False
).iloc[0]["Algoritma"]

st.success(f"🏆 Model Terbaik: **{best_model_name}**")

# ----------------------- ANALISIS LANJUTAN ------------------
st.subheader("📊 Analisis Lanjutan Model Terbaik")

best_pipeline = Pipeline([
    ("preprocess", preprocess),
    ("model", models[best_model_name])
])

best_pipeline.fit(X_train, y_train)
y_best = best_pipeline.predict(X_test)

# ----------------------- METRICS ---------------------------
acc = accuracy_score(y_test, y_best)
prec = precision_score(y_test, y_best)
rec = recall_score(y_test, y_best)
f1 = f1_score(y_test, y_best)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{acc:.3f}")
c2.metric("Precision", f"{prec:.3f}")
c3.metric("Recall", f"{rec:.3f}")
c4.metric("F1-Score", f"{f1:.3f}")

# ----------------------- CONFUSION MATRIX ------------------
st.subheader("🔢 Confusion Matrix")
cm = confusion_matrix(y_test, y_best)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# ----------------------- FEATURE IMPORTANCE ----------------
if best_model_name in ["Decision Tree", "Random Forest", "C5.0"]:
    st.subheader("⭐ Feature Importance")

    model_only = best_pipeline.named_steps["model"]
    importances = model_only.feature_importances_

    feature_names = best_pipeline.named_steps["preprocess"].get_feature_names_out()

    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).head(10)

    st.bar_chart(fi_df.set_index("Feature"))

# ----------------------- CATATAN ---------------------------
with st.expander("📘 Catatan Akademik"):
    st.markdown("""
- Dataset diinput melalui fitur upload CSV
- Lima algoritma klasifikasi dibandingkan
- Model terbaik dipilih berdasarkan F1-Score
- Analisis lanjutan mencakup metrik evaluasi dan visualisasi
""")