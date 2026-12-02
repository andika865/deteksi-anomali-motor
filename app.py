
import io
import streamlit as st
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import stft


# ==================================================
# KONFIGURASI APLIKASI
# ==================================================

st.set_page_config(
    page_title="Deteksi Anomali Motor",
    page_icon="🔊",
    layout="wide"
)

st.title("🔊 Pendeteksi Anomali Motor")
st.subheader("Sistem Deteksi Anomali Audio Motor Listrik")

st.write(
    "Analisis kondisi motor listrik berdasarkan gelombang audio, "
    "FFT, STFT, spectral entropy, RMS, dan fuzzy Inference."
)

st.divider()


# ==================================================
# FUNGSI FUZZY
# ==================================================

def trapezoid(x, a, b, c, d):

    if x <= a or x >= d:
        return 0.0

    if b <= x <= c:
        return 1.0

    if a < x < b:
        return (x - a) / (b - a) if b != a else 1.0

    if c < x < d:
        return (d - x) / (d - c) if d != c else 1.0

    return 0.0


def triangular(x, a, b, c):

    if x <= a or x >= c:
        return 0.0

    if x == b:
        return 1.0

    if x < b:
        return (x - a) / (b - a) if b != a else 1.0

    return (c - x) / (c - b) if c != b else 1.0


# ==================================================
# FUZZY INFERENCE SUGENO
# ==================================================

def fuzzy_inference(entropy, rms_level):

    e_low = trapezoid(entropy, 0.0, 0.0, 0.30, 0.55)
    e_mid = triangular(entropy, 0.30, 0.55, 0.80)
    e_high = trapezoid(entropy, 0.60, 0.80, 1.0, 1.0)

    r_low = trapezoid(rms_level, 0.0, 0.0, 0.30, 0.55)
    r_mid = triangular(rms_level, 0.30, 0.55, 0.80)
    r_high = trapezoid(rms_level, 0.60, 0.80, 1.0, 1.0)

    rules = [
        (min(e_low, r_low), 0.08),
        (min(e_low, r_mid), 0.15),
        (min(e_low, r_high), 0.38),
        (min(e_mid, r_low), 0.38),
        (min(e_mid, r_mid), 0.52),
        (min(e_mid, r_high), 0.76),
        (min(e_high, r_low), 0.55),
        (min(e_high, r_mid), 0.80),
        (min(e_high, r_high), 0.95)
    ]

    numerator = sum(a * b for a, b in rules)
    denominator = sum(a for a, b in rules)

    if denominator == 0:
        return 0.0

    return numerator / denominator


# ==================================================
# ANALISIS AUDIO
# ==================================================

def analyze_audio(audio, sample_rate):

    audio = np.asarray(audio, dtype=np.float64)

    # Stereo menjadi mono
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = np.nan_to_num(audio)

    if len(audio) < 2:
        raise ValueError("Audio terlalu pendek.")

    if sample_rate <= 0:
        raise ValueError("Sample rate tidak valid.")

    # Normalisasi audio
    peak = np.max(np.abs(audio))

    if peak > 1.0:
        audio = audio / peak

    # RMS
    rms = float(np.sqrt(np.mean(audio ** 2)))

    rms_dbfs = float(
        20 * np.log10(max(rms, 1e-10))
    )

    rms_level = float(
        np.clip((rms_dbfs + 50) / 45, 0, 1)
    )

    # Waktu untuk grafik gelombang
    time_axis = np.arange(len(audio)) / sample_rate

    # FFT
    fft_values = np.fft.rfft(audio)
    fft_magnitude = np.abs(fft_values)

    fft_frequency = np.fft.rfftfreq(
        len(audio),
        d=1 / sample_rate
    )

    # Normalisasi amplitudo FFT
    fft_amplitude = (
        2 * fft_magnitude / len(audio)
    )

    # STFT
    nperseg = min(2048, len(audio))

    freqs, times, Zxx = stft(
        audio,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=nperseg // 2
    )

    magnitude = np.abs(Zxx)

    # Spectral entropy
    power = magnitude ** 2

    total_power = np.sum(power, axis=0)

    probability = power / (
        total_power[np.newaxis, :] + 1e-12
    )

    entropy_per_frame = -np.sum(
        probability * np.log2(probability + 1e-12),
        axis=0
    )

    max_entropy = np.log2(max(len(freqs), 2))

    entropy = float(
        np.mean(entropy_per_frame) / max_entropy
    )

    entropy = float(
        np.clip(entropy, 0, 1)
    )

    # Fuzzy Sugeno
    score = fuzzy_inference(
        entropy,
        rms_level
    )

    # Kategori
    if score < 0.38:
        status = "NORMAL"
        alarm = "🟢"
        description = "Karakteristik audio berada pada kategori normal."

    elif score < 0.68:
        status = "ANOMALI SEDANG"
        alarm = "🟡"
        description = "Terdapat indikasi anomali sedang pada karakteristik audio."

    else:
        status = "ANOMALI"
        alarm = "🔴"
        description = "Terdapat indikasi anomali pada karakteristik audio."

    return {
        "audio": audio,
        "time_axis": time_axis,
        "fft_frequency": fft_frequency,
        "fft_amplitude": fft_amplitude,
        "freqs": freqs,
        "times": times,
        "magnitude": magnitude,
        "entropy": entropy,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "rms_level": rms_level,
        "score": score,
        "status": status,
        "alarm": alarm,
        "description": description
    }


# ==================================================
# INPUT FILE AUDIO
# ==================================================

st.header("1. Upload Audio Motor")

uploaded_file = st.file_uploader(
    "Pilih file audio motor",
    type=["wav", "flac", "ogg"]
)


# ==================================================
# PROSES AUDIO
# ==================================================

if uploaded_file is not None:

    st.audio(uploaded_file)

    try:

        audio_bytes = uploaded_file.getvalue()

        audio, sample_rate = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float64"
        )

        duration = len(audio) / sample_rate

        st.write(f"Sample rate: {sample_rate} Hz")
        st.write(f"Durasi audio: {duration:.2f} detik")

        result = analyze_audio(
            audio,
            sample_rate
        )

        st.success("Analisis audio berhasil dilakukan.")

        st.divider()

        # ==========================================
        # HASIL DETEKSI
        # ==========================================

        st.header("2. Hasil Deteksi Anomali")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Spectral Entropy",
            f"{result['entropy']:.4f}"
        )

        col2.metric(
            "RMS",
            f"{result['rms']:.4f}"
        )

        col3.metric(
            "RMS (dBFS)",
            f"{result['rms_dbfs']:.2f} dB"
        )

        st.subheader("Status Kondisi Motor")

        st.markdown(
            f"# {result['alarm']} {result['status']}"
        )

        st.write(result["description"])

        st.progress(
            result["score"],
            text=f"Skor fuzzy: {result['score']:.4f}"
        )

        st.caption(
            "Skor fuzzy bukan persentase probabilitas kerusakan."
        )

        st.divider()

        # ==========================================
        # GRAFIK 1: GELOMBANG AUDIO
        # ==========================================

        st.header("3. Grafik Gelombang Audio")
        st.caption("Domain waktu (Time Domain)")

        fig1, ax1 = plt.subplots(figsize=(12, 4))

        # Batasi titik grafik agar tetap ringan
        max_points = 20000
        step = max(1, len(result["audio"]) // max_points)

        ax1.plot(
            result["time_axis"][::step],
            result["audio"][::step],
            linewidth=0.7
        )

        ax1.set_title("Gelombang Audio Motor Listrik")
        ax1.set_xlabel("Waktu (detik)")
        ax1.set_ylabel("Amplitudo")
        ax1.grid(True)

        st.pyplot(fig1)
        plt.close(fig1)

        st.divider()

        # ==========================================
        # GRAFIK 2: GELOMBANG FREKUENSI FFT
        # ==========================================

        st.header("4. Grafik Gelombang Frekuensi")
        st.caption("Domain frekuensi (Frequency Domain) - FFT")

        fig2, ax2 = plt.subplots(figsize=(12, 4))

        ax2.plot(
            result["fft_frequency"],
            result["fft_amplitude"],
            linewidth=0.8
        )

        ax2.set_title("Spektrum Frekuensi Audio Motor")
        ax2.set_xlabel("Frekuensi (Hz)")
        ax2.set_ylabel("Amplitudo")
        ax2.set_xlim(0, sample_rate / 2)
        ax2.grid(True)

        st.pyplot(fig2)
        plt.close(fig2)

        # Frekuensi puncak
        if len(result["fft_amplitude"]) > 1:

            peak_index = np.argmax(
                result["fft_amplitude"][1:]
            ) + 1

            peak_frequency = result["fft_frequency"][peak_index]

            st.metric(
                "Frekuensi Puncak",
                f"{peak_frequency:.2f} Hz"
            )

        st.divider()

        # ==========================================
        # GRAFIK 3: SPEKTROGRAM STFT
        # ==========================================

        st.header("5. Spektrogram STFT")
        st.caption("Perubahan frekuensi terhadap waktu")

        fig3, ax3 = plt.subplots(figsize=(12, 5))

        magnitude_db = 20 * np.log10(
            result["magnitude"] + 1e-10
        )

        plot = ax3.pcolormesh(
            result["times"],
            result["freqs"],
            magnitude_db,
            shading="auto"
        )

        ax3.set_title("Spektrogram Audio Motor")
        ax3.set_xlabel("Waktu (detik)")
        ax3.set_ylabel("Frekuensi (Hz)")

        fig3.colorbar(
            plot,
            ax=ax3,
            label="Magnitudo (dB)"
        )

        st.pyplot(fig3)
        plt.close(fig3)

        st.divider()

        # ==========================================
        # INFORMASI
        # ==========================================

        st.header("6. Informasi Analisis")

        st.write(
            """
            **Metode analisis yang digunakan:**

            1. Time Domain: menampilkan bentuk gelombang audio terhadap waktu.
            2. FFT: menampilkan distribusi amplitudo terhadap frekuensi.
            3. STFT: menampilkan perubahan spektrum frekuensi terhadap waktu.
            4. RMS: mengukur energi rata-rata sinyal audio.
            5. Spectral Entropy: mengukur penyebaran energi spektrum.
            6. Fuzzy Sugeno: menggabungkan nilai RMS dan entropy untuk menghasilkan skor deteksi.
            """
        )

    except Exception as error:

        st.error("Terjadi kesalahan saat memproses audio.")

        st.code(str(error))

        st.info(
            "Periksa kembali file audio dan pastikan formatnya WAV, FLAC, atau OGG."
        )

else:

    st.info(
        "Upload file audio motor untuk menampilkan gelombang audio, "
        "spektrum frekuensi, dan spektrogram."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "SOIL AI | Sistem Deteksi Anomali Audio Motor Listrik"
)
