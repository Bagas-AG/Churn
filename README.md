# Prediksi Customer Churn (Mini Project End-to-End ML)

## Menjalankan
    pip install -r requirements.txt
    python train.py        # latih ulang, buat figures/ dan reports/metrics.json
    streamlit run app.py   # buka aplikasi di http://localhost:8501

## Isi
- data/telco.csv : Telco Customer Churn (Kaggle blastchar/telco-customer-churn),
  diunduh dari https://github.com/IBM/telco-customer-churn-on-icp4d
- train.py : EDA, preprocessing, tuning 3 model, evaluasi
- models/churn_pipeline.joblib : pipeline terbaik + ambang keputusan
- app.py : aplikasi Streamlit
https://churndataset.streamlit.app/
