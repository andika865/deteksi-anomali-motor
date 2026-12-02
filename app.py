import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import pandas as pd

from scipy.signal import stft, resample_poly
from scipy.fft import rfft, rfftfreq
from scipy.stats import median_abs_deviation
from io import BytesIO
from math import gcd

# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Deteksi Anomali Suara Mesin",
    page_icon="📊",
    layout="wide"
)

TARGET_SR = 16000

st.title("SISTEM DETEKSI ANOMALI SUARA MESIN")
st.caption(
    "Analisis audio menggunakan FFT, STFT, "
    "Entropy, dan Fuzzy Inference"
)

st.markdown("---")


# ==========================================
# MEMBACA FILE AUDIO
# ==========================================

def load_audio(file):

    audio, sr = sf.read(file)

    # Mengubah stereo menjadi mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resampling menjadi 16 kHz
    if sr != TARGET_SR:
        faktor = gcd(int(sr), TARGET_SR)

        audio = resample_poly(
            audio,
            TARGET_SR // faktor,
            int(sr) // faktor
        )

        sr = TARGET_SR

    audio = audio.astype(np.float64)

    # Normalisasi amplitudo
    peak = np.max(np.abs(audio))

    if peak > 0:
        audio = audio / peak

    return audio, sr


# ==========================================
# EKSTRAKSI FITUR AUDIO
# ==========================================

def extract_features(audio, sr):

    n = len(audio)

    if n < 256:
        raise ValueError("Audio terlalu pendek.")

    # FFT
    spectrum = np.abs(rfft(audio))
    frequencies = rfftfreq(n, 1 / sr)

    power = spectrum ** 2

    # Menghindari pembagian nol
    power_sum = np.sum(power) + 1e-12

    probability = power / power_sum

    # Spectral Entropy
    entropy = -np.sum(
        probability * np.log2(probability + 1e-12)
    )

    entropy = entropy / np.log2(len(probability))

    # STFT
    f, t, Z = stft(
        audio,
        fs=sr,
        nperseg=1024,
        noverlap=512
    )

    magnitude = np.abs(Z)

    # RMS
    rms = np.sqrt(np.mean(audio ** 2))

    # Spectral Centroid
    centroid = np.sum(
        frequencies * spectrum
    ) / (np.sum(spectrum) + 1e-12)

    # Spectral Bandwidth
    bandwidth = np.sqrt(
        np.sum(
            ((frequencies - centroid) ** 2) * spectrum
        ) / (np.sum(spectrum) + 1e-12)
    )

    # Spectral Flatness
    flatness = (
        np.exp(np.mean(np.log(spectrum + 1e-12)))
        / (np.mean(spectrum) + 1e-12)
    )

    features = np.array([
        rms,
        centroid,
        bandwidth,
        entropy,
        flatness
    ])

    return {
        "features": features,
        "frequencies": frequencies,
        "spectrum": spectrum,
        "stft_f": f,
        "stft_t": t,
        "stft_Z": magnitude
    }


# ==========================================
# FUZZY INFERENCE SYSTEM
# ==========================================

def membership(x):

    # Fungsi keanggotaan LOW
    low = max(0, min(1, (2 - x) / 2))

    # Fungsi keanggotaan MEDIUM
    medium = max(
        0,
        min(x / 2, (4 - x) / 2)
    )

    # Fungsi keanggotaan HIGH
    high = max(0, min(1, (x - 2) / 2))

    return low, medium, high


def fuzzy_inference(deviation, entropy_deviation):

    d_low, d_mid, d_high = membership(deviation)

    e_low, e_mid, e_high = membership(entropy_deviation)

    # Aturan fuzzy:
    # 1. Penyimpangan rendah dan entropy rendah = normal
    # 2. Penyimpangan sedang = kemungkinan anomali
    # 3. Penyimpangan tinggi = anomali

    rules = [
        (min(d_low, e_low), 10),
        (min(d_low, e_mid), 30),
        (min(d_mid, e_low), 40),
        (min(d_mid, e_mid), 65),
        (min(d_mid, e_high), 80),
        (min(d_high, e_low), 85),
        (min(d_high, e_mid), 95),
        (min(d_high, e_high), 100),
        (min(d_low, e_high), 60)
    ]

    numerator = sum(
        strength * output
        for strength, output in rules
    )

    denominator = sum(
        strength for strength, output in rules
    )

    if denominator == 0:
        score = 0
    else:
        score = numerator / denominator

    return score


# ==========================================
# PENGATURAN SIDEBAR
# ==========================================

st.sidebar.header("Pengaturan Sistem")

st.sidebar.write("Masukkan data suara normal sebagai referensi.")

normal_files = st.sidebar.file_uploader(
    "Upload file WAV NORMAL",
    type=["wav"],
    accept_multiple_files=True
)

st.sidebar.markdown("---")

test_file = st.file_uploader(
    "Upload file WAV yang akan diuji",
    type=["wav"]
)

st.sidebar.markdown("---")

threshold = st.sidebar.slider(
    "Batas klasifikasi anomali (%)",
    min_value=30,
    max_value=90,
    value=50
)


# ==========================================
# PROSES DATA NORMAL
# ==========================================

if normal_files:

    normal_features = []

    for file in normal_files:

        try:
            audio, sr = load_audio(file)

            result = extract_features(audio, sr)

            normal_features.append(
                result["features"]
            )

        except Exception as e:
            st.error(f"Gagal membaca {file.name}: {e}")

    if len(normal_features) >= 2:

        normal_features = np.array(normal_features)

        # Statistik referensi normal
        reference = np.median(
            normal_features,
            axis=0
        )

        mad = median_abs_deviation(
            normal_features,
            axis=0
        )

        # Skala robust agar tidak terjadi pembagian nol
        scale = np.maximum(
            1.4826 * mad,
            np.maximum(
                np.abs(reference) * 0.01,
                1e-8
            )
        )

        st.sidebar.success(
            f"{len(normal_features)} data normal berhasil diproses."
        )

    else:

        reference = None
        scale = None

        st.sidebar.warning(
            "Upload minimal 2 file normal."
        )

else:

    reference = None
    scale = None


# ==========================================
# ANALISIS AUDIO UJI
# ==========================================

if test_file is not None:

    if reference is None:

        st.warning(
            "Upload minimal 2 file audio normal terlebih dahulu."
        )

    else:

        try:

            audio, sr = load_audio(test_file)

            result = extract_features(audio, sr)

            features = result["features"]

            # Menghitung penyimpangan fitur
            z_scores = np.abs(
                (features - reference) / scale
            )

            deviation = np.mean(z_scores)

            entropy_deviation = z_scores[3]

            # Fuzzy Inference
            fuzzy_score = fuzzy_inference(
                deviation,
                entropy_deviation
            )

            if fuzzy_score >= threshold:
                prediction = "ANOMALI"
            else:
                prediction = "NORMAL"

            st.markdown("---")

            st.header("HASIL ANALISIS")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Kondisi Suara",
                prediction
            )

            col2.metric(
                "Fuzzy Score",
                f"{fuzzy_score:.2f}%"
            )

            col3.metric(
                "Sampling Rate",
                f"{sr} Hz"
            )

            if prediction == "ANOMALI":
                st.error(
                    "Terdeteksi penyimpangan karakteristik suara."
                )
            else:
                st.success(
                    "Karakteristik suara mendekati referensi normal."
                )

            st.markdown("---")

            # ==================================
            # GRAFIK 1: GELOMBANG AUDIO
            # ==================================

            st.subheader("1. Gelombang Audio Domain Waktu")

            time = np.arange(len(audio)) / sr

            fig1, ax1 = plt.subplots(figsize=(12, 3))

            ax1.plot(time, audio)

            ax1.set_xlabel("Waktu (detik)")
            ax1.set_ylabel("Amplitudo")
            ax1.set_title("Sinyal Audio")

            ax1.grid(True)

            st.pyplot(fig1)
            plt.close(fig1)

            # ==================================
            # GRAFIK 2: FFT
            # ==================================

            st.subheader("2. Grafik FFT Domain Frekuensi")

            fig2, ax2 = plt.subplots(figsize=(12, 3))

            ax2.plot(
                result["frequencies"],
                result["spectrum"]
            )

            ax2.set_xlabel("Frekuensi (Hz)")
            ax2.set_ylabel("Magnitudo")
            ax2.set_title("Fast Fourier Transform")

            ax2.set_xlim(0, sr / 2)
            ax2.grid(True)

            st.pyplot(fig2)
            plt.close(fig2)

            # ==================================
            # GRAFIK 3: STFT / SFFT
            # ==================================

            st.subheader(
                "3. Grafik SFFT / STFT (Spektrogram)"
            )

            fig3, ax3 = plt.subplots(figsize=(12, 4))

            magnitude_db = 20 * np.log10(
                result["stft_Z"] + 1e-10
            )

            image = ax3.pcolormesh(
                result["stft_t"],
                result["stft_f"],
                magnitude_db,
                shading="auto",
                cmap="viridis"
            )

            ax3.set_xlabel("Waktu (detik)")
            ax3.set_ylabel("Frekuensi (Hz)")
            ax3.set_title("Short-Time Fourier Transform")

            fig3.colorbar(
                image,
                ax=ax3,
                label="Magnitudo (dB)"
            )

            st.pyplot(fig3)
            plt.close(fig3)

            # ==================================
            # TABEL FITUR AUDIO
            # ==================================

            st.markdown("---")

            st.subheader("4. Hasil Ekstraksi Fitur")

            table = pd.DataFrame({
                "Parameter": [
                    "RMS",
                    "Spectral Centroid",
                    "Spectral Bandwidth",
                    "Spectral Entropy",
                    "Spectral Flatness"
                ],

                "Nilai Audio Uji": features,

                "Nilai Referensi Normal": reference,

                "Penyimpangan (Z-Score)": z_scores
            })

            st.dataframe(
                table,
                use_container_width=True
            )

            st.markdown("---")

            st.subheader("5. Hasil Fuzzy Inference")

            st.progress(
                min(100, int(fuzzy_score))
            )

            st.write(
                f"Nilai penyimpangan rata-rata: {deviation:.4f}"
            )

            st.write(
                f"Penyimpangan entropy: {entropy_deviation:.4f}"
            )

            st.write(
                f"Nilai fuzzy: {fuzzy_score:.2f}%"
            )

            st.info(
                "Klasifikasi menggunakan statistik data normal "
                "dan aturan fuzzy yang telah ditentukan."
            )

        except Exception as e:

            st.error(f"Terjadi kesalahan: {e}")

else:

    st.info(
        "Silakan upload data normal dan file audio yang akan diuji."
    )
