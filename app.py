# Jalankan: streamlit run app.py
# Satu folder: app.py, image_processing.py (dari Revo), model.joblib (dari Evan), requirements.txt
import joblib
import streamlit as st
from PIL import Image

from image_processing import photo_to_features  # process_image + extract_features, sama dengan Colab

st.title("Klasifikasi Sampah: Organik atau Anorganik")
st.caption("Unggah atau foto satu benda. Cakupan mengikuti dataset Waste Classification Data (kelas O dan R).")


@st.cache_resource
def muat_model():
    return joblib.load("model.joblib")


unggahan = st.file_uploader("Pilih foto JPG atau PNG", type=["jpg", "jpeg", "png"])
kamera = st.camera_input("Atau ambil foto dengan kamera")
berkas = unggahan or kamera  # unggahan didahulukan bila keduanya ada

if berkas is None:
    st.info("Belum ada foto. Unggah foto atau ambil foto dengan kamera.")
else:
    try:
        fitur = photo_to_features(berkas)  # ValueError bila foto tidak bisa dibuka
        berkas.seek(0)
        pratinjau = Image.open(berkas).convert("RGB")
    except ValueError:
        st.error("Foto tidak bisa dibuka. Silakan pilih atau ambil foto lain.")
    else:
        st.image(pratinjau, width=300)
        st.success(f"Perkiraan kelas: {muat_model().predict(fitur)[0]}")
        st.caption("Hasil bisa meleset untuk benda di luar cakupan dataset atau latar yang sangat berbeda.")
