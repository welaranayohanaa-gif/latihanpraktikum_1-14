import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Diabetes", page_icon="💎", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&family=Pacifico&display=swap');
.stApp {background: linear-gradient(-45deg,#87ceeb,#a9dcf5,#7ec8ee,#bfe6fa);
  background-size: 400% 400%; animation: ombak 12s ease infinite;}
@keyframes ombak {0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
.stApp, .stApp p, .stApp label {color:#0b3558; font-family:'Poppins',sans-serif;}
header[data-testid="stHeader"] {background:transparent;}
h1 {font-family:'Pacifico',cursive !important; text-align:center; color:#0b4f7d !important;
  text-shadow:0 0 8px #fff,0 0 20px #fff;}
h3 {color:#0b4f7d !important; text-shadow:0 0 8px #fff;}
.block-container {background:rgba(255,255,255,.55); border:2px solid #fff; border-radius:30px;
  padding:3rem 2rem; margin-top:3rem; box-shadow:0 0 30px #5bb8e8;}
.stNumberInput input {background:#f4fbff !important; color:#06245c !important; font-weight:600;}
.stButton button {width:100%; border:0; border-radius:50px; padding:.8rem;
  background:linear-gradient(90deg,#38a9e0,#7dd3fc,#38a9e0); background-size:200%;
  animation:ombak 3s linear infinite; box-shadow:0 0 18px #5bb8e8;}
.stButton button p {font-weight:800; font-size:1.2rem;}
.stButton button:hover {transform:scale(1.04);}
.block-container {max-width:1100px;}
section[data-testid="stSidebar"] {background:#d6efff;}
[data-testid="stMetric"] {background:rgba(255,255,255,.7); border-radius:18px; padding:1rem; box-shadow:0 0 12px #5bb8e8;}
</style>
""", unsafe_allow_html=True)

paket = joblib.load("model_terbaik.joblib")
X = paket["data"]
df = pd.read_csv("diabetes.csv")

st.sidebar.title("💎 DiaCek")
menu = st.sidebar.radio("Menu", ["📊 Dashboard", "🔮 Prediksi", "🏆 Performa Model"])
st.sidebar.write("Model:", paket["nama"])


def diagram(judul, kolom, batas, label):
    grup = pd.cut(df[kolom], bins=batas, labels=label)
    data = df.groupby(grup, observed=False)["Outcome"].mean().reset_index()
    data[kolom] = data[kolom].astype(str)
    st.subheader(judul)
    grafik = alt.Chart(data).mark_bar(color="#1e88c8", cornerRadiusEnd=8).encode(
        x=alt.X("Outcome:Q", title="Persentase diabetes", axis=alt.Axis(format="%")),
        y=alt.Y(f"{kolom}:N", sort=None, title=None),
        tooltip=[kolom, alt.Tooltip("Outcome:Q", format=".1%")],
    ).properties(height=220, background="transparent")
    st.altair_chart(grafik, use_container_width=True, theme=None)


if menu == "📊 Dashboard":
    st.title("💎 Dashboard Diabetes 💎")
    a, b, c, d = st.columns(4)
    a.metric("Total data", len(df))
    b.metric("Kasus diabetes", int(df["Outcome"].sum()))
    c.metric("Persentase", f"{df['Outcome'].mean():.1%}")
    d.metric("Rata-rata glukosa", f"{df.loc[df['Glucose'] > 0, 'Glucose'].mean():.1f}")

    a, b, c = st.columns(3)
    with a:
        diagram("Menurut usia", "Age", [0, 30, 40, 50, 120],
                ["21-30", "31-40", "41-50", "Di atas 50"])
    with b:
        diagram("Menurut BMI", "BMI", [0, 25, 30, 35, 100],
                ["Sampai 25", "25-30", "30-35", "Di atas 35"])
    with c:
        diagram("Menurut glukosa", "Glucose", [0, 99, 125, 150, 300],
                ["Sampai 99", "100-125", "126-150", "Di atas 150"])

elif menu == "🔮 Prediksi":
    st.title("🩺 Prediksi Diabetes 🩺")
    isian = {}
    kiri, kanan = st.columns(2)
    for i, nama in enumerate(X.columns):
        kotak = kiri if i % 2 == 0 else kanan
        desimal = {"BMI": 1, "DiabetesPedigreeFunction": 3}.get(nama, 0)
        isian[nama] = kotak.number_input(
            nama, min_value=0.0, value=float(round(X[nama].median(), desimal)),
            step=10.0 ** -desimal, format=f"%.{desimal}f")

    if st.button("🔮 Prediksi Sekarang 🔮"):
        data = pd.DataFrame([isian])
        model = paket["model"]
        peluang = model.predict_proba(data)[0]
        if model.predict(data)[0] == 1:
            st.error("Hasil prediksi: Diabetes (1)")
        else:
            st.success("Hasil prediksi: Tidak diabetes (0)")
        st.metric("Peluang diabetes", f"{peluang[1]:.1%}")
        st.progress(float(peluang[1]))
        st.caption("Untuk tugas kuliah, bukan diagnosis medis.")

else:
    st.title("🏆 Performa Model 🏆")
    tabel = paket["tabel"]
    st.dataframe(tabel, hide_index=True, use_container_width=True)
    st.bar_chart(tabel.set_index("Model")[["F1 CV", "Akurasi Test", "F1 Test"]],
                 stack=False)
    st.write("Model terbaik (F1 CV tertinggi):", paket["nama"])
