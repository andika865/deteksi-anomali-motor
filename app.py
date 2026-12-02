import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import pandas as pd

from scipy.signal import stft, resample_poly
from scipy.fft import rfft, rfftfreq
from scipy.stats import median_abs_deviation
from math import gcd

# =====================================
# KONFIGURASI
# =====================================

st.set_page_config(
    page_title="Deteksi Anomali Suara Mesin",
    page_icon="📊",
    layout="wide"
)

SR_TARGET = 16000

st.title("SISTEM DETEKSI ANOMALI SUARA MESIN")
st.write(
    "Analisis menggunakan FFT, STFT, "
    "Entropy, dan Fuzzy Inference"
)

st.divider()


# =====================================
# MEMBACA AUDIO
# =====================================

def load_audio(file):

    file.seek(0)

    audio, sr = sf.read(file)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != SR_TARGET:

        faktor = gcd(int(sr), SR_TARGET)

        audio = resample_poly(
            audio,
            SR_TARGET // faktor,
            int(sr) // faktor
        )

        sr = SR_TARGET

    audio = audio.astype(float)

    peak = np.max(np.abs(audio))

    if peak > 0:
        audio = audio / peak

    return audio, sr


# =====================================
# FFT, STFT, ENTROPY
# =====================================

def extract_features(audio, sr):

    n = len(audio)

    if n < 1024:
        raise ValueError("Durasi audio terlalu pendek.")

    # FFT
    spectrum = np.abs(rfft(audio))
    frequencies = rfftfreq(n, 1 / sr)

    power = spectrum ** 2

    probability = power / (np.sum(power) + 1e-12)

    # Spectral Entropy
    entropy = -np.sum(
        probability * np.log2(probability + 1e-12)
    )

    entropy /= np.log2(len(probability))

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


# =====================================
# FUZZY INFERENCE
# =====================================

def membership(x):

    low = max(0, min(1, (2 - x) / 2))

    medium = max(
        0,
        min(x / 2, (4 - x) / 2)
    )

    high = max(0, min(1, (x - 2) / 2))

    return low, medium, high


def fuzzy_inference(deviation, entropy_deviation):

    dl, dm, dh = membership(deviation)

    el, em, eh = membership(entropy_deviation)

    rules = [
        (min(dl, el), 10),
        (min(dl, em), 30),
        (min(dm, el), 40),
        (min(dm, em), 65),
        (min(dm, eh), 80),
        (min(dh, el), 85),
        (min(dh, em), 95),
        (min(dh, eh), 100),
        (min(dl, eh), 60)
    ]

    numerator = sum(a * b for a, b in rules)
    denominator = sum(a for a, b in rules)

    if denominator == 0:
        return 0

    return numerator / denominator


# =====================================
# BAGIAN UPLOAD FILE
# =====================================

st.header("1. Upload Dataset Audio")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Data Referensi NORMAL")

    normal_files = st.file_uploader(
        "Pilih beberapa file WAV normal",
        type=["wav"],
        accept_multiple_files=True,
        key="normal_upload"
    )

    if normal_files:
        st.success(
            f"{len(normal_files)} file normal dipilih."
        )

with col2:

    st.subheader("Data AUDIO PENGUJIAN")

    test_files = st.file_uploader(
        "Pilih beberapa file WAV untuk diuji",
        type=["wav"],
        accept_multiple_files=True,
        key="test_upload"
    )

    if test_files:
        st.success(
            f"{len(test_files)} file pengujian dipilih."
        )


# =====================================
# PENGATURAN KLASIFIKASI
# =====================================

threshold = st.slider(
    "Batas klasifikasi anomali (%)",
    30, 90, 50
)

st.divider()


# =====================================
# TOMBOL ANALISIS
# =====================================

if st.button(
    "MULAI ANALISIS",
    type="primary",
    use_container_width=True
):

    if not normal_files or len(normal_files) < 2:

        st.error(
            "Silakan upload minimal 2 file audio NORMAL."
        )

    elif not test_files:

        st.error(
            "Silakan upload minimal 1 file audio pengujian."
        )

    else:

        try:

            # -----------------------------
            # PROSES DATA NORMAL
            # -----------------------------

            normal_features = []

            progress = st.progress(0)

            status = st.empty()

            for i, file in enumerate(normal_files):

                status.write(
                    f"Membaca data normal: {file.name}"
                )

                audio, sr = load_audio(file)

                result = extract_features(audio, sr)

                normal_features.append(
                    result["features"]
                )

                progress.progress(
                    int((i + 1) / len(normal_files) * 40)
                )

            normal_features = np.array(
                normal_features
            )

            # Referensi normal
            reference = np.median(
                normal_features,
                axis=0
            )

            mad = median_abs_deviation(
                normal_features,
                axis=0
            )

            scale = np.maximum(
                1.4826 * mad,
                np.maximum(
                    np.abs(reference) * 0.01,
                    1e-8
                )
            )

            # -----------------------------
            # PROSES FILE PENGUJIAN
            # -----------------------------

            results = []

            for i, file in enumerate(test_files):

                status.write(
                    f"Menganalisis: {file.name}"
                )

                audio, sr = load_audio(file)

                result = extract_features(audio, sr)

                features = result["features"]

                z_scores = np.abs(
                    (features - reference) / scale
                )

                deviation = np.mean(z_scores)

                entropy_deviation = z_scores[3]

                fuzzy_score = fuzzy_inference(
                    deviation,
                    entropy_deviation
                )

                prediction = (
                    "ANOMALI"
                    if fuzzy_score >= threshold
                    else "NORMAL"
                )

                results.append({
                    "nama": file.name,
                    "audio": audio,
                    "sr": sr,
                    "result": result,
                    "features": features,
                    "z_scores": z_scores,
                    "deviation": deviation,
                    "entropy_deviation": entropy_deviation,
                    "fuzzy": fuzzy_score,
                    "prediction": prediction
                })

                progress.progress(
                    40 + int(
                        (i + 1) / len(test_files) * 60
                    )
                )

            status.success("Analisis selesai!")

            # -----------------------------
            # RINGKASAN HASIL
            # -----------------------------

            st.divider()

            st.header("2. Hasil Klasifikasi")

            summary = pd.DataFrame([
                {
                    "Nama File": r["nama"],
                    "Fuzzy Score (%)": round(r["fuzzy"], 2),
                    "Kondisi": r["prediction"]
                }
                for r in results
            ])

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            normal_count = sum(
                r["prediction"] == "NORMAL"
                for r in results
            )

            anomaly_count = sum(
                r["prediction"] == "ANOMALI"
                for r in results
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("Jumlah Pengujian", len(results))
            c2.metric("NORMAL", normal_count)
            c3.metric("ANOMALI", anomaly_count)

            # -----------------------------
            # GRAFIK SETIAP FILE
            # -----------------------------

            st.divider()

            st.header("3. Grafik Analisis Audio")

            for index, r in enumerate(results):

                st.subheader(
                    f"File {index + 1}: {r['nama']}"
                )

                if r["prediction"] == "NORMAL":
                    st.success(
                        f"HASIL: NORMAL | Fuzzy: {r['fuzzy']:.2f}%"
                    )
                else:
                    st.error(
                        f"HASIL: ANOMALI | Fuzzy: {r['fuzzy']:.2f}%"
                    )

                audio = r["audio"]
                sr = r["sr"]
                data = r["result"]

                # GRAFIK GELOMBANG AUDIO
                st.write("A. Gelombang Audio")

                time = np.arange(len(audio)) / sr

                fig, ax = plt.subplots(figsize=(12, 3))

                ax.plot(time, audio)

                ax.set_xlabel("Waktu (detik)")
                ax.set_ylabel("Amplitudo")
                ax.set_title("Gelombang Audio")

                ax.grid(True)

                st.pyplot(fig)
                plt.close(fig)

                # GRAFIK FFT
                st.write("B. Gelombang FFT")

                fig, ax = plt.subplots(figsize=(12, 3))

                ax.plot(
                    data["frequencies"],
                    data["spectrum"]
                )

                ax.set_xlabel("Frekuensi (Hz)")
                ax.set_ylabel("Magnitudo")
                ax.set_title("Fast Fourier Transform")

                ax.set_xlim(0, sr / 2)
                ax.grid(True)

                st.pyplot(fig)
                plt.close(fig)

                # GRAFIK STFT
                st.write("C. Grafik SFFT / STFT")

                fig, ax = plt.subplots(figsize=(12, 4))

                magnitude_db = 20 * np.log10(
                    data["stft_Z"] + 1e-10
                )

                image = ax.pcolormesh(
                    data["stft_t"],
                    data["stft_f"],
                    magnitude_db,
                    shading="auto",
                    cmap="viridis"
                )

                ax.set_xlabel("Waktu (detik)")
                ax.set_ylabel("Frekuensi (Hz)")
                ax.set_title("Spektrogram STFT")

                fig.colorbar(
                    image,
                    ax=ax,
                    label="Magnitudo (dB)"
                )

                st.pyplot(fig)
                plt.close(fig)

                # TABEL FITUR
                st.write("D. Ekstraksi Fitur")

                feature_table = pd.DataFrame({
                    "Parameter": [
                        "RMS",
                        "Spectral Centroid",
                        "Spectral Bandwidth",
                        "Spectral Entropy",
                        "Spectral Flatness"
                    ],
                    "Audio Pengujian": r["features"],
                    "Referensi Normal": reference,
                    "Z-Score": r["z_scores"]
                })

                st.dataframe(
                    feature_table,
                    use_container_width=True,
                    hide_index=True
                )

                st.write("E. Fuzzy Inference")

                st.progress(
                    min(100, int(r["fuzzy"]))
                )

                st.write(
                    f"Nilai Fuzzy: {r['fuzzy']:.2f}%"
                )

                st.divider()

            st.success(
                "Seluruh file audio berhasil dianalisis."
            )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat analisis: {e}"
            )
