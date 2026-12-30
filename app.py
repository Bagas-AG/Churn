"""Aplikasi prediksi churn. Jalankan: streamlit run app.py"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="Prediksi Churn Pelanggan", layout="wide")


@st.cache_resource
def load():
    return joblib.load(ROOT / "models" / "churn_pipeline.joblib")


bundle = load()
report = json.loads((ROOT / "reports" / "metrics.json").read_text())
YN = ["No", "Yes"]

with st.sidebar:
    st.header("Data pelanggan")
    contract = st.selectbox("Kontrak", ["Month-to-month", "One year", "Two year"])
    tenure = st.slider("Lama berlangganan (bulan)", 0, 72, 5)
    monthly = st.slider("Biaya bulanan (USD)", 18.0, 120.0, 80.0)
    internet = st.selectbox("Internet", ["Fiber optic", "DSL", "No"])
    payment = st.selectbox("Metode pembayaran", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    support = st.radio("Dukungan teknis", YN, horizontal=True)
    with st.expander("Data lainnya (opsional)"):
        d = {"gender": st.selectbox("Jenis kelamin", ["Female", "Male"])}
        for col, label, default in [
                ("SeniorCitizen", "Lansia", 0), ("Partner", "Punya pasangan", 0),
                ("Dependents", "Punya tanggungan", 0), ("PhoneService", "Layanan telepon", 1),
                ("MultipleLines", "Banyak saluran", 0), ("OnlineSecurity", "Keamanan online", 0),
                ("OnlineBackup", "Backup online", 0), ("DeviceProtection", "Proteksi perangkat", 0),
                ("StreamingTV", "Streaming TV", 0), ("StreamingMovies", "Streaming film", 0),
                ("PaperlessBilling", "Tagihan tanpa kertas", 1)]:
            d[col] = st.selectbox(label, YN, index=default)

d.update(Contract=contract, tenure=tenure, MonthlyCharges=monthly, InternetService=internet,
         PaymentMethod=payment, TechSupport=support, TotalCharges=tenure * monthly)
if d["PhoneService"] == "No":
    d["MultipleLines"] = "No phone service"
if internet == "No":
    for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies"]:
        d[col] = "No internet service"

st.title("Prediksi Customer Churn")
st.write("Mini Project End-to-End Machine Learning dengan siklus CRISP-DM.")
tab1, tab2, tab3 = st.tabs(["Prediksi", "Komparasi Model", "Dataset"])

with tab1:
    score = float(bundle["pipeline"].predict_proba(pd.DataFrame([d]))[0, 1])
    churn = score >= bundle["threshold"]
    a, b, c = st.columns(3)
    a.metric("Hasil prediksi", "CHURN" if churn else "BERTAHAN", border=True)
    b.metric("Skor risiko churn", f"{score:.1%}", border=True)
    c.metric("ROC-AUC data uji", f"{report['results'][report['best']]['test']['roc_auc']:.3f}", border=True)
    st.subheader("Skor tiap kelas")
    st.progress(score, text=f"Churn {score:.1%}")
    st.progress(1 - score, text=f"Bertahan {1 - score:.1%}")
    st.caption(f"Ambang keputusan churn: {bundle['threshold']:.0%}. Skor bukan probabilitas terkalibrasi. "
               "Data yang tidak diubah memakai nilai awal di bagian 'Data lainnya'.")

with tab2:
    rows = [{"Algoritma": n, "ROC-AUC (CV)": r["cv"]["roc_auc"], "ROC-AUC (uji)": r["test"]["roc_auc"],
             "F1 (uji)": r["test"]["f1"], "Recall (uji)": r["test"]["recall"],
             "Accuracy (uji)": r["test"]["accuracy"],
             "Status": "Terpilih" if n == report["best"] else ""}
            for n, r in report["results"].items()]
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
    st.image(str(ROOT / "figures" / "model_comparison.png"), width=800)

with tab3:
    st.write("Telco Customer Churn: 7.043 pelanggan, 19 fitur, 26,5% churn.")
    st.dataframe(pd.read_csv(ROOT / "data" / "telco.csv").head(20), hide_index=True)
