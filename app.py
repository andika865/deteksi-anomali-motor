
import streamlit as st
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import stft
import io


# =====================================================
# KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Pendeteksi Anomali Motor",
    page_icon="🔊",
    layout="wide"
)


# =====================================================
# CSS DASHBOARD
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f6fa;
}

[data-testid="stSidebar"] {
    background-color: #172b4d;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 34px;
    font-weight: 700;
    color: #172b4d;
}

.subtitle {
    font-size: 15px;
    color: #64748b;
    margin-bottom: 25px;
}

.section-title {
    font-size: 22px;
    font-weight: 650;
    color: #172b4d;
    margin-top: 20px;
}

.result-card {
    background-color: white;
    border-radius: 12px;
    padding: 20px;
    border: 1px solid #e2e8f0;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">PENDETEKSI ANOMALI MOTOR</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Sistem Deteksi Kondisi Motor Listrik Berdasarkan '
    'Analisis Sinyal Audio'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("Pendeteksi Motor")

    st.write("Sistem Analisis Audio Motor Listrik")

    st.divider()

    st.subheader("Metode Analisis")

    st.write("1. RMS")
    st.write("2. FFT")
    st.write("3. STFT")
    st.write("4. Spectral Entropy")
    st.write("5. Fuzzy Sugeno")

    st.divider()

    st.caption("Versi aplikasi 1.0")


# =====================================================
# FUNGSI MEMBERSHIP FUZZY
# =====================================================

def trapezoid(x, a, b, c, d):

    if x < a or x > d:
        return 0.0

    if b <= x <= c:
        return 1.0

    if a <= x < b:

        if b == a:
            return 1.0

        return (x - a) / (b - a)

    if c < x <= d:

        if d == c:
            return 1.0

        return (d - x) / (d - c)

    return 0.0


def triangular(x, a, b, c):

    if x < a or x > c:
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


# =====================================================
# FUZZY INFERENCE SYSTEM SUGENO
# =====================================================

def fuzzy_inference(entropy, rms_level):

    # =========================================
    # 1. FUZZIFIKASI INPUT SPECTRAL ENTROPY
    # =========================================

    e_low = trapezoid(entropy, 0.0, 0.0, 0.30, 0.55)
    e_mid = triangular(entropy, 0.30, 0.55, 0.80)
    e_high = trapezoid(entropy, 0.60, 0.80, 1.0, 1.0)

    # =========================================
    # 2. FUZZIFIKASI INPUT RMS
    # =========================================

    r_low = trapezoid(rms_level, 0.0, 0.0, 0.30, 0.55)
    r_mid = triangular(rms_level, 0.30, 0.55, 0.80)
    r_high = trapezoid(rms_level, 0.60, 0.80, 1.0, 1.0)

    # =========================================
    # 3. OUTPUT MEMBERSHIP FUNCTION
    # =========================================

    output_universe = np.linspace(0, 1, 1001)

    normal_mf = np.array([
        trapezoid(x, 0.0, 0.0, 0.20, 0.40)
        for x in output_universe
    ])

    medium_mf = np.array([
        triangular(x, 0.25, 0.50, 0.75)
        for x in output_universe
    ])

    anomaly_mf = np.array([
        trapezoid(x, 0.60, 0.80, 1.0, 1.0)
        for x in output_universe
    ])

    # =========================================
    # 4. ATURAN FUZZY MAMDANI
    # =========================================

    rules = [

        (min(e_low, r_low), "normal"),
        (min(e_low, r_mid), "normal"),
        (min(e_low, r_high), "medium"),

        (min(e_mid, r_low), "medium"),
        (min(e_mid, r_mid), "medium"),
        (min(e_mid, r_high), "anomaly"),

        (min(e_high, r_low), "medium"),
        (min(e_high, r_mid), "anomaly"),
        (min(e_high, r_high), "anomaly")

    ]

    # =========================================
    # 5. IMPLIKASI DAN AGREGASI
    # =========================================

    aggregated = np.zeros_like(output_universe)

    for strength, category in rules:

        if category == "normal":
            output_mf = normal_mf

        elif category == "medium":
            output_mf = medium_mf

        else:
            output_mf = anomaly_mf

        # Implikasi menggunakan MIN
        clipped = np.minimum(
            strength,
            output_mf
        )

        # Agregasi menggunakan MAX
        aggregated = np.maximum(
            aggregated,
            clipped
        )

    # =========================================
    # 6. DEFUZZIFIKASI CENTROID
    # =========================================

    area = np.sum(aggregated)

    if area == 0:
        return 0.0

    score = np.sum(
        output_universe * aggregated
    ) / area

    return float(np.clip(score, 0, 1))



# =====================================================
# FUNGSI ANALISIS AUDIO
# =====================================================

def analyze_audio(audio, sample_rate):

    # Konversi stereo menjadi mono

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = np.asarray(audio, dtype=np.float64)
    audio = np.nan_to_num(audio)

    if len(audio) < 2:
        raise ValueError(
            "Audio terlalu pendek untuk dianalisis."
        )

    if not np.any(audio):
        raise ValueError(
            "Audio kosong atau tidak memiliki sinyal."
        )

    # ---------------------------------------------
    # PERHITUNGAN RMS
    # ---------------------------------------------

    rms = np.sqrt(np.mean(audio ** 2))

    if rms > 0:
        rms_dbfs = 20 * np.log10(rms)
    else:
        rms_dbfs = -100.0

    rms_dbfs = float(np.clip(rms_dbfs, -100, 0))

    rms_level = float(
        np.clip((rms_dbfs + 50) / 45, 0, 1)
    )

    # ---------------------------------------------
    # DOMAIN WAKTU
    # ---------------------------------------------

    time_axis = (
        np.arange(len(audio)) / sample_rate
    )

    # ---------------------------------------------
    # FFT
    # ---------------------------------------------

    fft_result = np.fft.rfft(audio)

    fft_amplitude = (
        np.abs(fft_result) / len(audio)
    ) * 2

    frequency = np.fft.rfftfreq(
        len(audio),
        d=1 / sample_rate
    )

    # Frekuensi puncak selain DC

    if len(fft_amplitude) > 1:

        peak_index = (
            np.argmax(fft_amplitude[1:]) + 1
        )

        peak_frequency = float(
            frequency[peak_index]
        )

    else:
        peak_frequency = 0.0

    # ---------------------------------------------
    # STFT
    # ---------------------------------------------

    nperseg = min(2048, len(audio))

    noverlap = nperseg // 2

    frequencies, times, Zxx = stft(
        audio,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap
    )

    magnitude = np.abs(Zxx)

    # ---------------------------------------------
    # SPECTRAL ENTROPY
    # ---------------------------------------------

    power = np.mean(magnitude ** 2, axis=1)

    total_power = np.sum(power)

    if total_power > 0:

        probability = power / total_power

        probability = probability[
            probability > 0
        ]

        entropy = -np.sum(
            probability * np.log2(probability)
        )

        if len(power) > 1:

            max_entropy = np.log2(len(power))

            if max_entropy > 0:
                entropy = entropy / max_entropy
            else:
                entropy = 0.0

        else:
            entropy = 0.0

    else:
        entropy = 0.0

    entropy = float(
        np.clip(entropy, 0, 1)
    )

    # ---------------------------------------------
    # FUZZY SUGENO
    # ---------------------------------------------

    score = fuzzy_inference(
        entropy,
        rms_level
    )

    # ---------------------------------------------
    # KLASIFIKASI MOTOR
    # ---------------------------------------------

   
    # KLASIFIKASI HASIL FUZZY MAMDANI

    if score < 0.38:

        status = "NORMAL"
        alarm = "🟢"
        description = "Motor terindikasi dalam kondisi normal."

    elif score < 0.68:

        status = "ANOMALI SEDANG"
        alarm = "🟡"
        description = "Motor menunjukkan indikasi anomali sedang."

    else:

        status = "ANOMALI"
        alarm = "🔴"
        description = "Motor menunjukkan indikasi anomali tinggi."


    # ---------------------------------------------
    # HASIL ANALISIS
    # ---------------------------------------------

    return {

        "audio": audio,

        "sample_rate": sample_rate,

        "time_axis": time_axis,

        "frequency": frequency,

        "fft_amplitude": fft_amplitude,

        "frequencies": frequencies,

        "times": times,

        "stft": magnitude,

        "entropy": entropy,

        "rms": float(rms),

        "rms_dbfs": rms_dbfs,

        "rms_level": rms_level,

        "peak_frequency": peak_frequency,

        "score": score,

        "status": status,

        "alarm": alarm,

        "description": description

    }


# =====================================================
# UPLOAD AUDIO
# =====================================================

st.markdown(
    '<div class="section-title">1. Input Audio Motor</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Pilih file rekaman audio motor",
    type=["wav", "flac", "ogg"]
)

if uploaded_file is not None:

    st.audio(uploaded_file)

    try:

        audio, sample_rate = sf.read(
            io.BytesIO(uploaded_file.getvalue()),
            dtype="float64"
        )

        if sample_rate <= 0:
            raise ValueError(
                "Sample rate audio tidak valid."
            )

        result = analyze_audio(
            audio,
            sample_rate
        )

        st.success(
            "Audio berhasil dimuat dan dianalisis."
        )

        # =============================================
        # HASIL DETEKSI
        # =============================================

        st.markdown(
            '<div class="section-title">'
            '2. Hasil Deteksi Anomali'
            '</div>',
            unsafe_allow_html=True
        )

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

        # =============================================
        # STATUS MOTOR
        # =============================================

        st.markdown(
            '<div class="section-title">'
            'Status Kondisi Motor'
            '</div>',
            unsafe_allow_html=True
        )

        if result["status"] == "NORMAL":

            st.success(
                f"{result['alarm']} {result['status']}"
            )

        elif result["status"] == "ANOMALI SEDANG":

            st.warning(
                f"{result['alarm']} {result['status']}"
            )

        else:

            st.error(
                f"{result['alarm']} {result['status']}"
            )

        st.write(result["description"])

        st.progress(
            result["score"],
            text=(
                f"Skor fuzzy: "
                f"{result['score']:.4f}"
            )
        )

        st.caption(
            "Skor fuzzy merupakan nilai keluaran sistem, "
            "bukan persentase probabilitas kerusakan."
        )

        # =============================================
        # BATAS KLASIFIKASI
        # =============================================

        with st.expander(
            "Lihat rentang klasifikasi"
        ):

            st.write(
                "NORMAL: skor kurang dari 0,38"
            )

            st.write(
                "ANOMALI SEDANG: 0,38 sampai kurang dari 0,68"
            )

            st.write(
                "ANOMALI: skor 0,68 sampai 1,00"
            )

        # =============================================
        # INFORMASI TAMBAHAN
        # =============================================

        col4, col5 = st.columns(2)

        col4.metric(
            "Frekuensi Puncak",
            f"{result['peak_frequency']:.2f} Hz"
        )

        col5.metric(
            "Sample Rate",
            f"{result['sample_rate']} Hz"
        )

        # =============================================
        # GRAFIK GELOMBANG AUDIO
        # =============================================

        st.markdown(
            '<div class="section-title">'
            '3. Analisis Gelombang Audio'
            '</div>',
            unsafe_allow_html=True
        )

        fig1, ax1 = plt.subplots(
            figsize=(12, 4)
        )

        audio = result["audio"]
        time_axis = result["time_axis"]

        # Batasi titik grafik agar tetap ringan

        step = max(
            1,
            len(audio) // 20000
        )

        ax1.plot(
            time_axis[::step],
            audio[::step],
            linewidth=0.7
        )

        ax1.set_title(
            "Gelombang Audio Motor"
        )

        ax1.set_xlabel(
            "Waktu (detik)"
        )

        ax1.set_ylabel(
            "Amplitudo"
        )

        ax1.grid(True, alpha=0.3)

        fig1.tight_layout()

        st.pyplot(fig1)

        plt.close(fig1)

        # =============================================
        # GRAFIK FFT
        # =============================================

        st.markdown(
            '<div class="section-title">'
            '4. Analisis Spektrum Frekuensi (FFT)'
            '</div>',
            unsafe_allow_html=True
        )

        fig2, ax2 = plt.subplots(
            figsize=(12, 4)
        )

        ax2.plot(
            result["frequency"],
            result["fft_amplitude"],
            linewidth=0.8
        )

        ax2.set_title(
            "Spektrum Frekuensi Audio Motor"
        )

        ax2.set_xlabel(
            "Frekuensi (Hz)"
        )

        ax2.set_ylabel(
            "Amplitudo"
        )

        ax2.grid(True, alpha=0.3)

        fig2.tight_layout()

        st.pyplot(fig2)

        plt.close(fig2)

        # =============================================
        # GRAFIK STFT
        # =============================================

        st.markdown(
            '<div class="section-title">'
            '5. Spektrogram STFT'
            '</div>',
            unsafe_allow_html=True
        )

        fig3, ax3 = plt.subplots(
            figsize=(12, 5)
        )

        magnitude_db = 20 * np.log10(
            result["stft"] + 1e-10
        )

        image = ax3.pcolormesh(
            result["times"],
            result["frequencies"],
            magnitude_db,
            shading="auto",
            cmap="viridis"
        )

        ax3.set_title(
            "Spektrogram Audio Motor"
        )

        ax3.set_xlabel(
            "Waktu (detik)"
        )

        ax3.set_ylabel(
            "Frekuensi (Hz)"
        )

        fig3.colorbar(
            image,
            ax=ax3,
            label="Magnitudo (dB)"
        )

        fig3.tight_layout()

        st.pyplot(fig3)

        plt.close(fig3)

    except Exception as error:

        st.error(
            f"Terjadi kesalahan saat menganalisis audio: {error}"
        )

else:

    st.info(
        "Silakan unggah file audio motor untuk memulai analisis."
    )


# =====================================================
# FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        Pendeteksi Anomali Motor |
        Analisis Audio dengan Fuzzy Sugeno
    </div>
    """,
    unsafe_allow_html=True
)
