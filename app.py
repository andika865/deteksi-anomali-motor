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
# KONFIGURASI APLIKASI
# =====================================

st.set_page_config(
    page_title="Deteksi Anomali Suara Mesin",
    page_icon="📊",
    layout="wide"
)

SR_TARGET = 16000

st.title("SISTEM DETEKSI ANOMALI SUARA MESIN")
st.write(
    "Analisis karakteristik suara mesin menggunakan FFT, STFT, "
    "ekstraksi fitur, dan Fuzzy Inference."
)
st.divider()


# =====================================
# MEMBACA DAN MENYIAPKAN AUDIO
# =====================================

def load_audio(file):
    """Membaca audio, mengubah ke mono, resampling, dan normalisasi."""
    file.seek(0)
    audio, sr = sf.read(file)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = np.asarray(audio, dtype=np.float64)

    if len(audio) == 0:
        raise ValueError(f"File {file.name} tidak memiliki data audio.")

    if sr != SR_TARGET:
        faktor = gcd(int(sr), SR_TARGET)
        audio = resample_poly(
            audio,
            SR_TARGET // faktor,
            int(sr) // faktor
        )
        sr = SR_TARGET

    audio = np.nan_to_num(audio)

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    return audio, sr


# =====================================
# EKSTRAKSI FITUR FFT, STFT, DAN ENTROPY
# =====================================

def extract_features(audio, sr):
    n = len(audio)

    if n < 1024:
        raise ValueError("Durasi audio terlalu pendek. Minimal 1024 sampel.")

    # FFT
    spectrum = np.abs(rfft(audio))
    frequencies = rfftfreq(n, 1 / sr)
    power = spectrum ** 2

    # Spectral Entropy
    probability = power / (np.sum(power) + 1e-12)
    entropy = -np.sum(
        probability * np.log2(probability + 1e-12)
    )
    entropy /= np.log2(len(probability))
    entropy = float(np.clip(entropy, 0, 1))

    # STFT
    f, t, Z = stft(
        audio,
        fs=sr,
        nperseg=1024,
        noverlap=512
    )
    magnitude = np.abs(Z)

    # RMS
    rms = float(np.sqrt(np.mean(audio ** 2)))

    # Spectral Centroid
    centroid = float(
        np.sum(frequencies * spectrum)
        / (np.sum(spectrum) + 1e-12)
    )

    # Spectral Bandwidth
    bandwidth = float(np.sqrt(
        np.sum(((frequencies - centroid) ** 2) * spectrum)
        / (np.sum(spectrum) + 1e-12)
    ))

    # Spectral Flatness
    flatness = float(
        np.exp(np.mean(np.log(spectrum + 1e-12)))
        / (np.mean(spectrum) + 1e-12)
    )

    features = np.array([
        rms,
        centroid,
        bandwidth,
        entropy,
        flatness
    ], dtype=float)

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
    """Fungsi keanggotaan low, medium, dan high."""
    low = max(0, min(1, (2 - x) / 2))
    medium = max(0, min(x / 2, (4 - x) / 2))
    high = max(0, min(1, (x - 2) / 2))
    return low, medium, high


def fuzzy_inference(deviation, entropy_deviation):
    """Menghasilkan skor fuzzy 0 sampai 100."""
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

    numerator = sum(activation * output for activation, output in rules)
    denominator = sum(activation for activation, output in rules)

    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def classify_condition(fuzzy_score, normal_threshold, anomaly_threshold):
    """Klasifikasi tiga kategori berdasarkan dua threshold manual."""
    if fuzzy_score < normal_threshold:
        return "NORMAL"
    elif fuzzy_score < anomaly_threshold:
        return "ANOMALI SEDANG"
    return "ANOMALI"


# =====================================
# UPLOAD DATASET AUDIO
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
        st.success(f"{len(normal_files)} file normal dipilih.")

with col2:
    st.subheader("Data AUDIO PENGUJIAN")
    test_files = st.file_uploader(
        "Pilih beberapa file WAV untuk diuji",
        type=["wav"],
        accept_multiple_files=True,
        key="test_upload"
    )

    if test_files:
        st.success(f"{len(test_files)} file pengujian dipilih.")


# =====================================
# PENGATURAN THRESHOLD MANUAL
# =====================================

st.divider()
st.header("2. Pengaturan Threshold Manual")
st.caption(
    "Masukkan dua nilai batas skor Fuzzy (0–100). "
    "Nilai ini menentukan pemisah tiga kategori hasil."
)

threshold_col1, threshold_col2 = st.columns(2)

with threshold_col1:
    normal_threshold = st.number_input(
        "Batas maksimum NORMAL (%)",
        min_value=0.0,
        max_value=100.0,
        value=35.0,
        step=1.0,
        help="Skor fuzzy di bawah nilai ini diklasifikasikan NORMAL."
    )

with threshold_col2:
    anomaly_threshold = st.number_input(
        "Batas mulai ANOMALI (%)",
        min_value=0.0,
        max_value=100.0,
        value=70.0,
        step=1.0,
        help="Skor fuzzy sama dengan atau di atas nilai ini diklasifikasikan ANOMALI."
    )

st.info(
    f"Aturan klasifikasi: NORMAL < {normal_threshold:.1f}%  |  "
    f"ANOMALI SEDANG: {normal_threshold:.1f}% sampai < "
    f"{anomaly_threshold:.1f}%  |  "
    f"ANOMALI ≥ {anomaly_threshold:.1f}%."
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
        st.error("Silakan upload minimal 2 file audio NORMAL.")

    elif not test_files:
        st.error("Silakan upload minimal 1 file audio pengujian.")

    elif normal_threshold >= anomaly_threshold:
        st.error(
            "Pengaturan threshold tidak valid. "
            "Batas maksimum NORMAL harus lebih kecil daripada "
            "batas mulai ANOMALI."
        )

    else:
        try:
            # ---------------------------------
            # PROSES DATA REFERENSI NORMAL
            # ---------------------------------

            normal_features = []
            progress = st.progress(0)
            status = st.empty()

            for i, file in enumerate(normal_files):
                status.write(f"Membaca data normal: {file.name}")
                audio, sr = load_audio(file)
                result = extract_features(audio, sr)
                normal_features.append(result["features"])

                progress.progress(
                    int((i + 1) / len(normal_files) * 40)
                )

            normal_features = np.asarray(normal_features, dtype=float)

            # Referensi normal menggunakan median
            reference = np.median(normal_features, axis=0)

            # Skala penyimpangan menggunakan MAD
            mad = median_abs_deviation(
                normal_features,
                axis=0
            )

            scale = np.maximum(
                1.4826 * mad,
                np.maximum(np.abs(reference) * 0.01, 1e-8)
            )

            # ---------------------------------
            # PROSES FILE PENGUJIAN
            # ---------------------------------

            results = []

            for i, file in enumerate(test_files):
                status.write(f"Menganalisis: {file.name}")

                audio, sr = load_audio(file)
                result = extract_features(audio, sr)
                features = result["features"]

                z_scores = np.abs((features - reference) / scale)

                deviation = float(np.mean(z_scores))
                entropy_deviation = float(z_scores[3])

                fuzzy_score = fuzzy_inference(
                    deviation,
                    entropy_deviation
                )

                prediction = classify_condition(
                    fuzzy_score,
                    normal_threshold,
                    anomaly_threshold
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
                    40 + int((i + 1) / len(test_files) * 60)
                )

            status.success("Analisis selesai!")

            # ---------------------------------
            # RINGKASAN HASIL KLASIFIKASI
            # ---------------------------------

            st.divider()
            st.header("3. Hasil Klasifikasi")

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
                r["prediction"] == "NORMAL" for r in results
            )
            medium_count = sum(
                r["prediction"] == "ANOMALI SEDANG" for r in results
            )
            anomaly_count = sum(
                r["prediction"] == "ANOMALI" for r in results
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Jumlah Pengujian", len(results))
            c2.metric("NORMAL", normal_count)
            c3.metric("ANOMALI SEDANG", medium_count)
            c4.metric("ANOMALI", anomaly_count)

            # Unduh ringkasan hasil
            csv_data = summary.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "DOWNLOAD HASIL ANALISIS (CSV)",
                data=csv_data,
                file_name="hasil_deteksi_anomali.csv",
                mime="text/csv"
            )

            # ---------------------------------
            # GRAFIK ANALISIS SETIAP FILE
            # ---------------------------------

            st.divider()
            st.header("4. Grafik Analisis Audio")

            for index, r in enumerate(results):
                st.subheader(f"File {index + 1}: {r['nama']}")

                if r["prediction"] == "NORMAL":
                    st.success(
                        f"HASIL: NORMAL | Fuzzy Score: {r['fuzzy']:.2f}%"
                    )
                elif r["prediction"] == "ANOMALI SEDANG":
                    st.warning(
                        f"HASIL: ANOMALI SEDANG | "
                        f"Fuzzy Score: {r['fuzzy']:.2f}%"
                    )
                else:
                    st.error(
                        f"HASIL: ANOMALI | Fuzzy Score: {r['fuzzy']:.2f}%"
                    )

                audio = r["audio"]
                sr = r["sr"]
                data = r["result"]

                # Gelombang audio
                st.write("A. Gelombang Audio")
                time_axis = np.arange(len(audio)) / sr

                fig, ax = plt.subplots(figsize=(12, 3))
                ax.plot(time_axis, audio)
                ax.set_xlabel("Waktu (detik)")
                ax.set_ylabel("Amplitudo")
                ax.set_title("Gelombang Audio")
                ax.grid(True)
                st.pyplot(fig)
                plt.close(fig)

                # FFT
                st.write("B. Gelombang FFT")
                fig, ax = plt.subplots(figsize=(12, 3))
                ax.plot(data["frequencies"], data["spectrum"])
                ax.set_xlabel("Frekuensi (Hz)")
                ax.set_ylabel("Magnitudo")
                ax.set_title("Fast Fourier Transform")
                ax.set_xlim(0, sr / 2)
                ax.grid(True)
                st.pyplot(fig)
                plt.close(fig)

                # STFT
                st.write("C. Grafik STFT")
                fig, ax = plt.subplots(figsize=(12, 4))
                magnitude_db = 20 * np.log10(data["stft_Z"] + 1e-10)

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
                fig.colorbar(image, ax=ax, label="Magnitudo (dB)")
                st.pyplot(fig)
                plt.close(fig)

                # Tabel fitur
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

                # Fuzzy inference
                st.write("E. Fuzzy Inference")
                st.progress(
                    min(100, max(0, int(round(r["fuzzy"]))))
                )
                st.write(f"Nilai Fuzzy: {r['fuzzy']:.2f}%")
                st.caption(
                    f"Deviasi rata-rata: {r['deviation']:.3f} | "
                    f"Deviasi entropy: {r['entropy_deviation']:.3f}"
                )

                st.divider()

            st.success("Seluruh file audio berhasil dianalisis.")

        except Exception as e:
            st.error(f"Terjadi kesalahan saat analisis: {e}")
