"""Pengolahan foto dan ekstraksi fitur (Kelompok 4 DSGA).

Dipakai bersama oleh notebook Colab dan aplikasi Streamlit supaya foto dataset
dan foto unggahan diproses dengan cara yang sama.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog

# Pengaturan tunggal agar Colab dan aplikasi memakai nilai yang sama.
IMAGE_SIZE = (128, 128)      # lebar x tinggi piksel setelah diseragamkan
HIST_BINS = 32               # jumlah rentang nilai per kanal warna
HOG_ORIENTATIONS = 9         # jumlah arah tepi
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)
CLASSES = ["Organik", "Anorganik"]  # urutan label dari notebook


def process_image(source, size=IMAGE_SIZE):
    """Buka foto (path atau file unggahan), samakan ke RGB, lalu ubah ukurannya.

    - Foto dari HP diputar sesuai info rotasi (EXIF) agar tegak seperti yang terlihat.
    - Foto PNG dengan latar transparan ditempel ke latar putih (latar foto dataset putih).
    Mengembalikan array uint8 berbentuk (tinggi, lebar, 3).
    Jika foto tidak bisa dibuka, muncul ValueError yang menyebut file bermasalah.
    """
    nama = getattr(source, "name", None) or str(source)
    try:
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image)
            if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
                rgba = image.convert("RGBA")
                latar = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                image = Image.alpha_composite(latar, rgba)
            image = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.uint8)
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError(f"Foto tidak bisa dibuka: {Path(nama).name}") from error


def extract_features(rgb_array):
    """Gabungkan histogram warna dan HOG dalam urutan tetap.

    Urutan: histogram R, G, B (masing-masing HIST_BINS, dinormalisasi jumlah = 1)
    lalu HOG dari foto abu-abu. Panjang fitur selalu sama untuk ukuran foto yang sama.
    """
    histogram = []
    for kanal in range(3):
        hitungan, _ = np.histogram(rgb_array[:, :, kanal], bins=HIST_BINS, range=(0, 256))
        histogram.append(hitungan / hitungan.sum())

    abu_abu = np.asarray(Image.fromarray(rgb_array).convert("L"), dtype=np.float64) / 255.0
    fitur_hog = hog(
        abu_abu,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return np.concatenate(histogram + [fitur_hog]).astype(np.float32)


def photo_to_features(source):
    """Satu langkah dari foto ke satu baris fitur (bentuk 1 x jumlah fitur)."""
    return extract_features(process_image(source)).reshape(1, -1)
