import base64
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from PIL import Image

from image_processing import photo_to_features  

FOLDER = Path(__file__).parent


@st.cache_resource
def muat_model():
    return joblib.load("model.joblib")


def klasifikasi():
    st.title("♻️ Klasifikasi Sampah")
    st.caption("Unggah atau foto satu benda untuk tahu apakah termasuk organik (O) atau anorganik (R).")

    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        st.subheader("📷 Input Foto")
        unggahan = st.file_uploader("Pilih foto JPG atau PNG", type=["jpg", "jpeg", "png"])
        kamera = st.camera_input("Atau ambil foto dengan kamera")
    berkas = unggahan or kamera  

    with kanan, st.container(border=True):
        st.subheader("🔍 Hasil")
        if berkas is None:
            st.info("Belum ada foto. Unggah foto atau ambil foto dengan kamera.")
            return
        try:
            fitur = photo_to_features(berkas)  
            berkas.seek(0)
            pratinjau = Image.open(berkas).convert("RGB")
        except ValueError:
            st.error("Foto tidak bisa dibuka. Silakan pilih atau ambil foto lain.")
            return

        st.image(pratinjau, width=300)
        model = muat_model()
        kelas = model.predict(fitur)[0]
        st.success(f"Perkiraan kelas: **{kelas}**")
        if hasattr(model, "predict_proba"):
            nilai = float(model.predict_proba(fitur)[0][list(model.classes_).index(kelas)])
            st.metric("Confidence", f"{nilai:.1%}")
            st.progress(nilai)
        else:
            st.caption("Model ini tidak menyediakan nilai confidence.")
        st.caption("Hasil bisa meleset untuk benda di luar cakupan dataset atau latar yang sangat berbeda.")


def dataset():
    st.title("Dataset CSV")
    daftar_csv = sorted(FOLDER.glob("*.csv"))
    if not daftar_csv:
        st.info("Belum ada file CSV di folder aplikasi.")
    for path in daftar_csv:
        with st.expander(path.name):
            st.dataframe(pd.read_csv(path))


def proses_colab():
    st.title("Proses di Colab")
    daftar_nb = sorted(FOLDER.glob("*.ipynb"))
    if not daftar_nb:
        st.info("Belum ada file .ipynb di folder aplikasi.")
    for path in daftar_nb:
        for sel in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            isi = "".join(sel["source"])
            if sel["cell_type"] == "markdown":
                st.markdown(isi)
            elif sel["cell_type"] == "code":
                st.code(isi, language="python")
                for hasil in sel.get("outputs", []):
                    data = hasil.get("data", {})
                    if "image/png" in data:
                        st.image(base64.b64decode(data["image/png"]))
                    else:
                        teks = "".join(hasil.get("text") or data.get("text/plain") or "")
                        if teks:
                            st.text(teks)


st.set_page_config(page_title="Klasifikasi Sampah", page_icon="♻️", layout="wide")

st.navigation(
    [
        st.Page(klasifikasi, title="Klasifikasi", icon="♻️"),
        st.Page(dataset, title="Dataset", icon="📊"),
        st.Page(proses_colab, title="Proses Colab", icon="🧪"),
    ],
    position="top",
).run()