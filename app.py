
import io
import streamlit as st
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import stft


# ==================================================
# KONFIGURASI HALAMAN
# ==================================================

st.set_page_config(
    page_title="SOIL AI - Deteksi Anomali Motor",
    page_icon="🔊",
    layout="wide"
)

st.title("🔊 Sistem Deteksi Anomali Audio Motor Listrik")
st.write(
    "Aplikasi analisis suara motor listrik menggunakan "
    "STFT, spectral entropy, RMS, dan logika fuzzy Sugeno."
)

st.divider()


# ==================================================
# FUNGSI MEMBERSHIP FUZZY
# ==================================================

def trapezoid(x, a, b, c, d):
    """Fungsi keanggotaan trapesium."""

    if x <= a or x >= d:
        return 0.0

    if b <= x <= c:
        return 1.0

    if a < x < b:
        if b == a:
            return 1.0
        return (x - a) / (b - a)

    if c < x < d:
        if d == c:
            return 1.0
        return (d - x) / (d - c)

    return 0.0


def triangular(x, a, b, c):
    """Fungsi keanggotaan segitiga."""

    if x <= a or x >= c:
        return 0.0

    if x == b:
        return 1.0

    if x < b:
        if b == a:
            return 1.0
        return (x - a) / (b - a)

    if c == b:
        return 1.0

    return (c - x) / (c - b)


# ==================================================
# FUZZY INFERENCE SUGENO
# ==================================================

def fuzzy_inference(entropy, rms_level):

    # Membership spectral entropy
    e_low = trapezoid(entropy, 0.0, 0.0, 0.30, 0.55)
    e_mid = triangular(entropy, 0.30, 0.55, 0.80)
    e_high = trapezoid(entropy, 0.60, 0.80, 1.0, 1.0)

    # Membership RMS
    r_low = trapezoid(rms_level, 0.0, 0.0, 0.30, 0.55)
    r_mid = triangular(rms_level, 0.30, 0.55, 0.80)
    r_high = trapezoid(rms_level, 0.60, 0.80, 1.0, 1.0)

    # Aturan fuzzy Sugeno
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

    numerator = sum(weight * output for weight, output in rules)
    denominator = sum(weight for weight, output in rules)

    if denominator == 0:
        return 0.0

    return numerator / denominator


# ==================================================
# FUNGSI ANALISIS AUDIO
# ==================================================

def analyze_audio(audio, sample_rate):

    # Pastikan data audio berbentuk array
    audio = np.asarray(audio, dtype=np.float64)

    # Jika audio stereo, ubah menjadi mono
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    # Hilangkan nilai tidak valid
    audio = np.nan_to_num(audio)

    if len(audio) < 2:
        raise ValueError("Audio terlalu pendek untuk dianalisis.")

    if sample_rate <= 0:
        raise ValueError("Sample rate audio tidak valid.")

    # Normalisasi audio untuk perhitungan
    peak = np.max(np.abs(audio))

    if peak > 1.0:
        audio = audio / peak

    # ----------------------------------------------
    # 1. PERHITUNGAN RMS
    # ----------------------------------------------

    rms = float(np.sqrt(np.mean(audio ** 2)))

    rms_dbfs = float(
        20 * np.log10(max(rms, 1e-10))
    )

    # Normalisasi RMS menjadi 0 sampai 1
    rms_level = float(
        np.clip((rms_dbfs + 50) / 45, 0, 1)
    )

    # ----------------------------------------------
    # 2. ANALISIS STFT
    # ----------------------------------------------

    nperseg = min(2048, len(audio))

    freqs, times, Zxx = stft(
        audio,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=nperseg // 2
    )

    magnitude = np.abs(Zxx)

    # ----------------------------------------------
    # 3. SPECTRAL ENTROPY
    # ----------------------------------------------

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

    normalized_entropy = float(
        np.mean(entropy_per_frame) / max_entropy
    )

    normalized_entropy = float(
        np.clip(normalized_entropy, 0, 1)
    )

    # ----------------------------------------------
    # 4. FUZZY INFERENCE
    # ----------------------------------------------

    score = fuzzy_inference(
        normalized_entropy,
        rms_level
    )

    # ----------------------------------------------
    # 5. KATEGORI HASIL
    # ----------------------------------------------

    if score < 0.38:
        status = "NORMAL"
        alarm = "🟢"
        description = "Karakteristik audio berada pada kategori normal."

    elif score < 0.68:
        status = "ANOMALI SEDANG"
        alarm = "🟡"
        description = "Karakteristik audio menunjukkan indikasi anomali sedang."

    else:
        status = "ANOMALI"
        alarm = "🔴"
        description = "Karakteristik audio menunjukkan indikasi anomali."

    return {
        "freqs": freqs,
        "times": times,
        "magnitude": magnitude,
        "entropy": normalized_entropy,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "rms_level": rms_level,
        "score": score,
        "status": status,
        "alarm": alarm,
        "description": description
    }


# ==================================================
# INPUT AUDIO
# ==================================================

st.subheader("1. Masukkan File Audio Motor")

uploaded_file = st.file_uploader(
    "Pilih file audio motor",
    type=["wav", "flac", "ogg"],
    help="Format yang didukung: WAV, FLAC, dan OGG."
)


# ==================================================
# PROSES ANALISIS
# ==================================================

if uploaded_file is not None:

    st.audio(uploaded_file)

    st.write("Nama file:", uploaded_file.name)

    try:

        # Membaca file audio
        audio_bytes = uploaded_file.getvalue()

        audio, sample_rate = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float64"
        )

        duration = len(audio) / sample_rate

        st.write(f"Sample rate: {sample_rate} Hz")
        st.write(f"Durasi audio: {duration:.2f} detik")

        st.divider()

        st.subheader("2. Proses Deteksi")

        with st.spinner("Sedang menganalisis audio..."):

            result = analyze_audio(
                audio,
                sample_rate
            )

        st.success("Analisis audio berhasil dilakukan.")

        # ------------------------------------------
        # HASIL DETEKSI
        # ------------------------------------------

        st.subheader("3. Hasil Deteksi Anomali")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="Spectral Entropy",
                value=f"{result['entropy']:.4f}"
            )

        with col2:
            st.metric(
                label="RMS",
                value=f"{result['rms']:.4f}"
            )

        with col3:
            st.metric(
                label="RMS (dBFS)",
                value=f"{result['rms_dbfs']:.2f} dB"
            )

        st.divider()

        # ------------------------------------------
        # STATUS
        # ------------------------------------------

        st.subheader("4. Status Kondisi Motor")

        st.markdown(
            f"## {result['alarm']} {result['status']}"
        )

        st.write(result["description"])

        st.progress(
            float(result["score"]),
            text=f"Skor fuzzy: {result['score']:.4f}"
        )

        st.caption(
            "Skor fuzzy merupakan keluaran model aturan Sugeno, "
            "bukan persentase probabilitas kerusakan motor."
        )

        st.divider()

        # ------------------------------------------
        # SPEKTROGRAM
        # ------------------------------------------

        st.subheader("5. Grafik Spektrogram STFT")

        fig, ax = plt.subplots(figsize=(12, 5))

        magnitude_db = 20 * np.log10(
            result["magnitude"] + 1e-10
        )

        plot = ax.pcolormesh(
            result["times"],
            result["freqs"],
            magnitude_db,
            shading="auto"
        )

        ax.set_title("Spektrogram Audio Motor")
        ax.set_xlabel("Waktu (detik)")
        ax.set_ylabel("Frekuensi (Hz)")

        fig.colorbar(
            plot,
            ax=ax,
            label="Magnitudo (dB)"
        )

        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # ------------------------------------------
        # INFORMASI
        # ------------------------------------------

        st.subheader("6. Informasi Analisis")

        st.write(
            """
            - STFT digunakan untuk mengubah sinyal audio ke domain waktu-frekuensi.
            - Spectral entropy digunakan untuk mengukur penyebaran energi spektrum.
            - RMS digunakan untuk mengukur tingkat energi sinyal audio.
            - Fuzzy Sugeno menggabungkan nilai entropy dan RMS untuk menghasilkan skor.
            """
        )

    except Exception as error:

        st.error("Terjadi kesalahan saat memproses audio.")

        st.code(str(error))

        st.info(
            "Pastikan file audio tidak rusak dan menggunakan "
            "format WAV, FLAC, atau OGG yang didukung."
        )

else:

    st.info(
        "Silakan unggah file audio motor untuk memulai proses deteksi."
    )


# ==================================================
# CATATAN APLIKASI
# ==================================================

st.divider()

st.caption(
    "SOIL AI - Sistem Deteksi Anomali Audio Motor Listrik | "
    "Analisis berbasis STFT, spectral entropy, RMS, dan fuzzy Sugeno."
)
