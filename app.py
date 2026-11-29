import io
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import stft

st.set_page_config(page_title="Deteksi Anomali Audio Motor", page_icon="🔊", layout="wide")

st.title("🔊 Sistem Deteksi Anomali Audio Motor Listrik")
st.caption("Analisis audio WAV menggunakan STFT, spectral entropy, dan fuzzy inference.")
st.warning(
    "Prototipe penelitian: hasil merupakan indikator anomali audio, bukan diagnosis otomatis "
    "jenis kerusakan fisik motor. Validasi menggunakan subset ToyADMOS dan pemeriksaan label tetap diperlukan."
)

def load_wav(uploaded_file):
    raw = uploaded_file.getvalue()
    sample_rate, data = wavfile.read(io.BytesIO(raw))
    if data.ndim == 2:
        data = data.astype(np.float64).mean(axis=1)
    else:
        data = data.astype(np.float64)

    if np.issubdtype(np.asarray(wavfile.read(io.BytesIO(raw))[1]).dtype, np.integer):
        info = np.iinfo(np.asarray(wavfile.read(io.BytesIO(raw))[1]).dtype)
        scale = max(abs(info.min), abs(info.max))
        data = data / scale
    else:
        data = data / (np.max(np.abs(data)) + 1e-12)

    data = np.nan_to_num(data)
    if len(data) < 256:
        raise ValueError("Audio terlalu pendek. Gunakan file WAV dengan minimal 256 sampel.")
    return int(sample_rate), data

def triangular(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / max(b - a, 1e-12)
    return (c - x) / max(c - b, 1e-12)

def trapezoid(x, a, b, c, d):
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / max(b - a, 1e-12)
    return (d - x) / max(d - c, 1e-12)

def fuzzy_inference(entropy, rms_level):
    # Membership input berada pada rentang 0..1.
    e_low = trapezoid(entropy, 0.0, 0.0, 0.25, 0.55)
    e_mid = triangular(entropy, 0.25, 0.5, 0.75)
    e_high = trapezoid(entropy, 0.55, 0.78, 1.0, 1.0)

    r_low = trapezoid(rms_level, 0.0, 0.0, 0.20, 0.50)
    r_mid = triangular(rms_level, 0.20, 0.5, 0.80)
    r_high = trapezoid(rms_level, 0.50, 0.78, 1.0, 1.0)

    y = np.linspace(0, 1, 501)
    out_low = np.maximum(0, np.minimum((0.45-y)/0.30, 1))
    out_mid = np.maximum(0, 1 - np.abs(y-0.5)/0.30)
    out_high = np.maximum(0, np.minimum((y-0.55)/0.30, 1))

    rules = [
        (min(e_low, r_low), out_low),
        (min(e_low, r_mid), out_low),
        (min(e_mid, r_low), out_mid),
        (min(e_mid, r_mid), out_mid),
        (min(e_high, r_low), out_mid),
        (min(e_low, r_high), out_mid),
        (min(e_mid, r_high), out_high),
        (min(e_high, r_mid), out_high),
        (min(e_high, r_high), out_high),
    ]
    aggregated = np.zeros_like(y)
    for strength, consequent in rules:
        aggregated = np.maximum(aggregated, np.minimum(strength, consequent))
    score = float(np.sum(y * aggregated) / (np.sum(aggregated) + 1e-12))
    return score

def analyze_audio(sample_rate, audio):
    nperseg = min(2048, len(audio))
    noverlap = min(nperseg - 1, nperseg // 2)
    freqs, times, z = stft(audio, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    magnitude = np.abs(z)
    power = magnitude ** 2

    frame_sum = power.sum(axis=0, keepdims=True) + 1e-12
    probabilities = power / frame_sum
    frame_entropy = -(probabilities * np.log2(probabilities + 1e-12)).sum(axis=0)
    max_entropy = math.log2(max(2, power.shape[0]))
    normalized_entropy = float(np.clip(np.mean(frame_entropy) / max_entropy, 0, 1))

    rms = float(np.sqrt(np.mean(audio ** 2)))
    rms_dbfs = float(20 * np.log10(rms + 1e-12))
    rms_level = float(np.clip((rms_dbfs + 60) / 60, 0, 1))
    score = fuzzy_inference(normalized_entropy, rms_level)

    if score >= 0.67:
        status = "Indikasi anomali tinggi"
        alarm = "TINGGI"
    elif score >= 0.40:
        status = "Indikasi anomali sedang"
        alarm = "SEDANG"
    else:
        status = "Indikasi anomali rendah"
        alarm = "RENDAH"

    return {
        "freqs": freqs, "times": times, "magnitude": magnitude,
        "entropy": normalized_entropy, "rms": rms, "rms_dbfs": rms_dbfs,
        "rms_level": rms_level, "score": score, "status": status, "alarm": alarm
    }

uploads = st.file_uploader(
    "Unggah satu atau beberapa file audio WAV",
    type=["wav"],
    accept_multiple_files=True,
    help="Gunakan file WAV. Audio stereo akan dikonversi menjadi mono."
)

if uploads:
    results = []
    for file in uploads:
        try:
            sr, audio = load_wav(file)
            result = analyze_audio(sr, audio)
            duration = len(audio) / sr
            results.append({
                "Nama file": file.name,
                "Sampling rate (Hz)": sr,
                "Durasi (detik)": round(duration, 3),
                "Spectral entropy": round(result["entropy"], 4),
                "RMS (dBFS)": round(result["rms_dbfs"], 2),
                "Skor fuzzy": round(result["score"], 4),
                "Level alarm": result["alarm"],
                "Hasil": result["status"],
                "_result": result,
                "_audio": audio,
                "_sr": sr
            })
        except Exception as exc:
            st.error(f"Gagal membaca {file.name}: {exc}")

    if results:
        st.subheader("Hasil analisis")
        summary = pd.DataFrame([{k:v for k,v in row.items() if not k.startswith("_")} for row in results])
        st.dataframe(summary, use_container_width=True, hide_index=True)

        csv = summary.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Unduh laporan CSV", csv, "laporan_deteksi_anomali.csv", "text/csv")

        names = [r["Nama file"] for r in results]
        selected = st.selectbox("Pilih audio untuk melihat detail", names)
        chosen = next(r for r in results if r["Nama file"] == selected)
        res, audio, sr = chosen["_result"], chosen["_audio"], chosen["_sr"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Skor fuzzy", f'{res["score"]:.3f}')
        c2.metric("Spectral entropy", f'{res["entropy"]:.3f}')
        c3.metric("Level alarm", res["alarm"])

        duration = len(audio) / sr
        time_axis = np.arange(len(audio)) / sr
        fig1, ax1 = plt.subplots(figsize=(11, 3))
        ax1.plot(time_axis, audio, linewidth=0.6)
        ax1.set_title("Waveform audio")
        ax1.set_xlabel("Waktu (detik)")
        ax1.set_ylabel("Amplitudo")
        ax1.grid(True, alpha=0.25)
        st.pyplot(fig1)
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(11, 4))
        mesh = ax2.pcolormesh(
            res["times"], res["freqs"],
            20*np.log10(res["magnitude"] + 1e-9),
            shading="auto"
        )
        ax2.set_title("Spektrogram STFT")
        ax2.set_xlabel("Waktu (detik)")
        ax2.set_ylabel("Frekuensi (Hz)")
        fig2.colorbar(mesh, ax=ax2, label="Magnitudo (dB)")
        st.pyplot(fig2)
        plt.close(fig2)

        st.subheader("Interpretasi")
        st.write(f"**Hasil:** {res['status']}.")
        st.write(
            f"Nilai spectral entropy = {res['entropy']:.4f}; RMS = {res['rms_dbfs']:.2f} dBFS; "
            f"skor fuzzy = {res['score']:.4f}."
        )
        st.info(
            "Ambang skor dan aturan fuzzy pada aplikasi ini merupakan aturan awal/prototipe. "
            "Kalibrasikan membership function dan ambang menggunakan data normal serta anomali "
            "ToyADMOS yang labelnya telah diverifikasi sebelum menarik kesimpulan penelitian."
        )
else:
    st.info("Silakan unggah file WAV untuk memulai analisis.")
    st.markdown(
        """
        **Alur sistem:** Upload WAV → validasi → STFT → spectral entropy dan RMS →
        fuzzy inference → visualisasi → ekspor laporan.
        """
    )

with st.expander("Tentang metode dan batasan"):
    st.markdown(
        """
        - **STFT:** mengubah sinyal audio menjadi representasi waktu-frekuensi.
        - **Spectral entropy:** mengukur sebaran energi spektrum; dihitung dan dinormalisasi ke rentang 0–1.
        - **Fuzzy inference:** menggabungkan spectral entropy dan level RMS melalui aturan fuzzy untuk menghasilkan skor indikator 0–1.
        - **Batasan:** skor ini belum merupakan model terlatih dan tidak menentukan jenis kerusakan motor. Hasil harus diuji dengan subset ToyADMOS yang sesuai dan label yang benar.
        """
    )
