import joblib, pandas as pd, streamlit as st

a = joblib.load("model.joblib")
st.title("Prediksi Kanker Payudara")
st.caption(f"Model: {a['nama']}. Hanya untuk pembelajaran, bukan alat diagnosis.")

nilai = {}
kolom = st.columns(2)
for i, f in enumerate(a["fitur"]):
    s = a["stat"][f]
    nilai[f] = kolom[i % 2].number_input(f, float(s["min"]), float(s["max"]),
                                         float(s["50%"]), format="%.4f")

if st.button("Prediksi"):
    p = a["model"].predict_proba(pd.DataFrame([nilai]))[0, 1]
    (st.error if p >= 0.5 else st.success)("Ganas" if p >= 0.5 else "Jinak")
    st.metric("Probabilitas ganas", f"{p:.1%}")
    st.progress(float(1 - p), text=f"Jinak: {1 - p:.1%}")
    st.progress(float(p), text=f"Ganas: {p:.1%}")
    st.subheader("Pengaruh fitur pada model")
    st.bar_chart(a["importance"])
