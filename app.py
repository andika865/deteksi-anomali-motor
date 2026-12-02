
import streamlit as st
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import io

from scipy.signal import stft


# =====================================================
# 1. KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="Pendeteksi Anomali Motor",
    page_icon="🔊",
    layout="wide"
)


# =====================================================
# 2. TAMPILAN DASHBOARD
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
    font-size: 32px;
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

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">PENDETEKSI ANOMALI MOTOR</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Sistem Identifikasi Kondisi Motor Listrik '
    'Berdasarkan Analisis Sinyal Audio'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# 4. SIDEBAR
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
    st.write("5. Fuzzy Inference Mamdani")

    st.divider()

    st.caption("Versi aplikasi 2.0")


# =====================================================
# 5. FUNGSI MEMBERSHIP TRAPEZOID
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


# =====================================================
# 6. FUNGSI MEMBERSHIP TRIANGULAR
# =====================================================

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
# 7. FUZZY INFERENCE SYSTEM MAMDANI
# =====================================================

def fuzzy_inference(entropy, rms_level):

    # ---------------------------------------------
    # A. FUZZIFIKASI SPECTRAL ENTROPY
    # ---------------------------------------------

    e_low = trapezoid(
        entropy, 0.0, 0.0, 0.30, 0.55
    )

    e_medium = triangular(
        entropy, 0.30, 0.55, 0.80
    )

    e_high = trapezoid(
        entropy, 0.60, 0.80, 1.0, 1.0
    )

    # ---------------------------------------------
    # B. FUZZIFIKASI RMS
    # ---------------------------------------------

    r_low = trapezoid(
        rms_level, 0.0, 0.0, 0.30, 0.55
    )

    r_medium = triangular(
        rms_level, 0.30, 0.55, 0.80
    )

    r_high = trapezoid(
        rms_level, 0.60, 0.80, 1.0, 1.0
    )

    # ---------------------------------------------
    # C. DOMAIN OUTPUT
    # ---------------------------------------------

    output = np.linspace(0, 1, 1001)

    # Output NORMAL

    normal_mf = np.array([
        trapezoid(x, 0.0, 0.0, 0.20, 0.40)
        for x in output
    ])

    # Output ANOMALI SEDANG

    medium_mf = np.array([
        triangular(x, 0.30, 0.50, 0.70)
        for x in output
    ])

    # Output ANOMALI

    anomaly_mf = np.array([
        trapezoid(x, 0.60, 0.80, 1.0, 1.0)
        for x in output
    ])

    # ---------------------------------------------
    # D. BASIS ATURAN FUZZY
    # ---------------------------------------------

    rules = [

        # Entropy rendah

        (min(e_low, r_low), "normal"),
        (min(e_low, r_medium), "normal"),
        (min(e_low, r_high), "medium"),

        # Entropy sedang

        (min(e_medium, r_low), "medium"),
        (min(e_medium, r_medium), "medium"),
        (min(e_medium, r_high), "anomaly"),

        # Entropy tinggi

        (min(e_high, r_low), "medium"),
        (min(e_high, r_medium), "anomaly"),
        (min(e_high, r_high), "anomaly")

    ]

    # ---------------------------------------------
    # E. IMPLIKASI DAN AGREGASI
    # ---------------------------------------------

    aggregated = np.zeros_like(output)

    for strength, category in rules:

        if category == "normal":

            membership = normal_mf

        elif category == "medium":

            membership = medium_mf

        else:

            membership = anomaly_mf

        # Implikasi MIN

        clipped = np.minimum(
            strength,
            membership
        )

        # Agregasi MAX

        aggregated = np.maximum(
            aggregated,
            clipped
        )

    # ---------------------------------------------
    # F. DEFUZZIFIKASI CENTROID
    # ---------------------------------------------

    total_area = np.sum(aggregated)

    if total_area == 0:

        score = 0.0

    else:

        score = np.sum(
            output * aggregated
        ) / total_area

    return float(np.clip(score, 0, 1))


# =====================================================
# 8. FUNGSI ANALISIS AUDIO
# =====================================================

def analyze_audio(audio, sample_rate):

    # ---------------------------------------------
    # A. PERSIAPAN AUDIO
    # ---------------------------------------------

    if audio.ndim > 1:

        audio = np.mean(
            audio,
            axis=1
        )

    audio = np.asarray(
        audio,
        dtype=np.float64
    )

    audio = np.nan_to_num(audio)

    if len(audio) < 2:

        raise ValueError(
            "File audio terlalu pendek."
        )

    if not np.any(audio):

        raise ValueError(
            "File audio tidak memiliki sinyal."
        )

    # ---------------------------------------------
    # B. PERHITUNGAN RMS
    # ---------------------------------------------

    rms = np.sqrt(
        np.mean(audio ** 2)
    )

    if rms > 0:

        rms_dbfs = 20 * np.log10(rms)

    else:

        rms_dbfs = -100.0

    rms_dbfs = float(
        np.clip(rms_dbfs, -100, 0)
    )

    # Normalisasi RMS

    rms_level = float(
        np.clip(
            (rms_dbfs + 50) / 45,
            0,
            1
        )
    )

    # ---------------------------------------------
    # C. DOMAIN WAKTU
    # ---------------------------------------------

    time_axis = (
        np.arange(len(audio)) / sample_rate
    )

    # ---------------------------------------------
    # D. FFT
    # ---------------------------------------------

    fft_result = np.fft.rfft(audio)

    fft_amplitude = (
        np.abs(fft_result) / len(audio)
    ) * 2

    frequency = np.fft.rfftfreq(
        len(audio),
        d=1 / sample_rate
    )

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
    # E. STFT
    # ---------------------------------------------

    nperseg = min(
        2048,
        len(audio)
    )

    noverlap = nperseg // 2

    frequencies, times, Zxx = stft(
        audio,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap
    )

    magnitude = np.abs(Zxx)

    # ---------------------------------------------
    # F. SPECTRAL ENTROPY
    # ---------------------------------------------

    power = np.mean(
        magnitude ** 2,
        axis=1
    )

    total_power = np.sum(power)

    if total_power > 0:

        probability = power / total_power

        probability = probability[
            probability > 0
        ]

        entropy = -np.sum(
            probability * np.log2(probability)
        )

        max_entropy = np.log2(len(power))

        if max_entropy > 0:

            entropy = entropy / max_entropy

        else:

            entropy = 0.0

    else:

        entropy = 0.0

    entropy = float(
        np.clip(entropy, 0, 1)
    )

    # ---------------------------------------------
    # G. FUZZY MAMDANI
    # ---------------------------------------------

    score = fuzzy_inference(
        entropy,
        rms_level
    )

    # ---------------------------------------------
    # H. KLASIFIKASI HASIL
    # ---------------------------------------------

    if score < 0.35:

        status = "NORMAL"

        alarm = "🟢"

        description = (
            "Motor terindikasi dalam kondisi normal "
            "berdasarkan hasil analisis audio."
        )

    elif score < 0.65:

        status = "ANOMALI SEDANG"

        alarm = "🟡"

        description = (
            "Motor menunjukkan indikasi anomali sedang. "
            "Disarankan melakukan pemeriksaan lebih lanjut."
        )

    else:

        status = "ANOMALI"

        alarm = "🔴"

        description = (
            "Motor menunjukkan indikasi anomali tinggi. "
            "Disarankan melakukan pemeriksaan kondisi motor."
        )

    # ---------------------------------------------
    # I. HASIL ANALISIS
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
# 9. INPUT FILE AUDIO
# =====================================================

st.markdown(
    '<div class="section-title">'
    '1. Input Audio Motor'
    '</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Masukkan file rekaman audio motor",
    type=["wav", "flac", "ogg"]
)


# =====================================================
# 10. PROSES ANALISIS
# =====================================================

if uploaded_file is not None:

    st.audio(uploaded_file)

    try:

        audio, sample_rate = sf.read(
            io.BytesIO(
                uploaded_file.getvalue()
            ),
            dtype="float64"
        )

        if sample_rate <= 0:

            raise ValueError(
                "Sample rate tidak valid."
            )

        result = analyze_audio(
            audio,
            sample_rate
        )

        st.success(
            "Audio berhasil dianalisis."
        )

        # =========================================
        # HASIL DETEKSI
        # =========================================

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
            "RMS dBFS",
            f"{result['rms_dbfs']:.2f} dB"
        )

        # =========================================
        # STATUS KONDISI MOTOR
        # =========================================

        st.markdown(
            '<div class="section-title">'
            '3. Status Kondisi Motor'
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

        st.write(
            result["description"]
        )

        st.progress(
            result["score"],
            text=(
                f"Skor Fuzzy Mamdani: "
                f"{result['score']:.4f}"
            )
        )

        st.caption(
            "Skor fuzzy adalah nilai keluaran sistem, "
            "bukan persentase probabilitas kerusakan."
        )

        with st.expander(
            "Lihat batas klasifikasi"
        ):

            st.write(
                "NORMAL: skor < 0,35"
            )

            st.write(
                "ANOMALI SEDANG: 0,35 sampai < 0,65"
            )

            st.write(
                "ANOMALI: 0,65 sampai 1,00"
            )

        # =========================================
        # INFORMASI AUDIO
        # =========================================

        st.markdown(
            '<div class="section-title">'
            '4. Informasi Audio'
            '</div>',
            unsafe_allow_html=True
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Frekuensi Puncak",
            f"{result['peak_frequency']:.2f} Hz"
        )

        col5.metric(
            "Sample Rate",
            f"{result['sample_rate']} Hz"
        )

        col6.metric(
            "Durasi Audio",
            f"{len(result['audio']) / result['sample_rate']:.2f} detik"
        )

        # =========================================
        # GRAFIK GELOMBANG AUDIO
        # =========================================

        st.markdown(
            '<div class="section-title">'
            '5. Grafik Gelombang Audio'
            '</div>',
            unsafe_allow_html=True
        )

        fig1, ax1 = plt.subplots(
            figsize=(12, 4)
        )

        step = max(
            1,
            len(result["audio"]) // 20000
        )

        ax1.plot(
            result["time_axis"][::step],
            result["audio"][::step],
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

        ax1.grid(
            True,
            alpha=0.3
        )

        fig1.tight_layout()

        st.pyplot(fig1)

        plt.close(fig1)

        # =========================================
        # GRAFIK FFT
        # =========================================

        st.markdown(
            '<div class="section-title">'
            '6. Spektrum Frekuensi FFT'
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

        ax2.grid(
            True,
            alpha=0.3
        )

        fig2.tight_layout()

        st.pyplot(fig2)

        plt.close(fig2)

        # =========================================
        # GRAFIK STFT
        # =========================================

        st.markdown(
            '<div class="section-title">'
            '7. Spektrogram STFT'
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
            f"Terjadi kesalahan: {error}"
        )

else:

    st.info(
        "Silakan masukkan file WAV, FLAC, atau OGG "
        "untuk memulai analisis."
    )


# =====================================================
# 11. FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        Pendeteksi Anomali Motor |
        Fuzzy Inference System Mamdani
    </div>
    """,
    unsafe_allow_html=True
)
