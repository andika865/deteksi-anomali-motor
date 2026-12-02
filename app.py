import io
import streamlit as st
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import stft

# =====================================================
# KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="Pendeteksi Anomali Motor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# TAMPILAN DASHBOARD
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #f3f5f8;
    color: #202938;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background-color: #17263c;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e2e7ee;
    padding: 18px;
    border-radius: 9px;
}

[data-testid="stMetricLabel"] {
    color: #68768a;
}

[data-testid="stMetricValue"] {
    color: #17263c;
}

.panel {
    background-color: white;
    border: 1px solid #e1e6ed;
    border-radius: 9px;
    padding: 18px;
    margin-bottom: 12px;
}

.status-normal {
    background: #e8f5ed;
    border-left: 5px solid #26945d;
    color: #17663f;
    padding: 17px;
    border-radius: 7px;
}

.status-medium {
    background: #fff5df;
    border-left: 5px solid #d99b25;
    color: #8a5b08;
    padding: 17px;
    border-radius: 7px;
}

.status-anomaly {
    background: #fdeaea;
    border-left: 5px solid #cc4545;
    color: #9d2929;
    padding: 17px;
    border-radius: 7px;
}

.footer {
    text-align: center;
    color: #8994a3;
    font-size: 12px;
    padding: 18px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# FUNGSI KEANGGOTAAN FUZZY
# =====================================================

def triangular(x, a, b, c):

    if x <= a or x >= c:
        return 0.0

    if x == b:
        return 1.0

    if x < b:
        return (x - a) / (b - a)

    return (c - x) / (c - b)


def trapezoid(x, a, b, c, d):

    if x < a or x > d:
        return 0.0

    if b <= x <= c:
        return 1.0

    if a <= x < b:
        return (x - a) / (b - a) if b != a else 1.0

    if c < x <= d:
        return (d - x) / (d - c) if d != c else 1.0

    return 0.0


# =====================================================
# FUZZY INFERENCE SYSTEM - MAMDANI
# =====================================================

def fuzzy_inference(entropy, rms_level):

    # Variabel input: spectral entropy
    e_low = trapezoid(entropy, 0.0, 0.0, 0.30, 0.55)
    e_mid = triangular(entropy, 0.30, 0.55, 0.80)
    e_high = trapezoid(entropy, 0.60, 0.80, 1.0, 1.0)

    # Variabel input: RMS
    r_low = trapezoid(rms_level, 0.0, 0.0, 0.30, 0.55)
    r_mid = triangular(rms_level, 0.30, 0.55, 0.80)
    r_high = trapezoid(rms_level, 0.60, 0.80, 1.0, 1.0)

    # Variabel output: tingkat anomali
    output = np.linspace(0, 1, 1001)

    normal = trapezoid(output, 0.0, 0.0, 0.20, 0.40)
    medium = triangular(output, 0.25, 0.50, 0.75)
    anomaly = trapezoid(output, 0.60, 0.80, 1.0, 1.0)

    # Aturan IF-THEN
    rules = [
        (min(e_low, r_low), normal),
        (min(e_low, r_mid), normal),
        (min(e_low, r_high), medium),

        (min(e_mid, r_low), medium),
        (min(e_mid, r_mid), medium),
        (min(e_mid, r_high), anomaly),

        (min(e_high, r_low), medium),
        (min(e_high, r_mid), anomaly),
        (min(e_high, r_high), anomaly)
    ]

    # Agregasi menggunakan operator MAX
    aggregated = np.zeros_like(output)

    for strength, membership in rules:
        clipped = np.minimum(strength, membership)
        aggregated = np.maximum(aggregated, clipped)

    # Defuzzifikasi centroid
    denominator = np.sum(aggregated)

    if denominator == 0:
        return 0.0

    score = np.sum(output * aggregated) / denominator

    return float(score)


# =====================================================
# ANALISIS AUDIO
# =====================================================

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

    # Normalisasi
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

    # Time Domain
    time_axis = np.arange(len(audio)) / sample_rate

    # FFT
    fft_values = np.fft.rfft(audio)

    fft_frequency = np.fft.rfftfreq(
        len(audio),
        d=1 / sample_rate
    )

    fft_amplitude = (
        2 * np.abs(fft_values) / len(audio)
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

    # Spectral Entropy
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

    entropy = float(np.clip(entropy, 0, 1))

    # Fuzzy Inference Mamdani
    score = fuzzy_inference(entropy, rms_level)

    # Klasifikasi
    if score < 0.38:
        status = "NORMAL"
        status_class = "status-normal"
        description = "Karakteristik audio berada pada kategori normal."

    elif score < 0.68:
        status = "ANOMALI SEDANG"
        status_class = "status-medium"
        description = "Terdapat indikasi anomali sedang pada karakteristik audio."

    else:
        status = "ANOMALI"
        status_class = "status-anomaly"
        description = "Terdapat indikasi anomali pada karakteristik audio."

    # Frekuensi dominan
    if len(fft_amplitude) > 1:
        peak_index = np.argmax(fft_amplitude[1:]) + 1
        peak_frequency = float(fft_frequency[peak_index])
    else:
        peak_frequency = 0.0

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
        "status_class": status_class,
        "description": description,
        "peak_frequency": peak_frequency
    }


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## Pendeteksi Anomali Motor")
    st.caption("Motor Condition Monitoring")

    st.divider()

    menu = st.radio(
        "MENU UTAMA",
        [
            "Dashboard",
            "Analisis Audio",
            "Tentang Sistem"
        ]
    )

    st.divider()

    st.markdown("**Informasi Sistem**")
    st.caption("Versi aplikasi: 2.0")
    st.caption("Metode: STFT, FFT, Fuzzy Mamdani")
    st.caption("Platform: Streamlit")


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div style="font-size:27px;font-weight:700;color:#17263c;">'
    'Pendeteksi Anomali Motor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div style="color:#718096;font-size:14px;">'
    'Sistem pemantauan kondisi motor listrik melalui analisis suara'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# DASHBOARD
# =====================================================

if menu == "Dashboard" or menu == "Analisis Audio":

    st.subheader("Analisis Kondisi Motor")

    uploaded_file = st.file_uploader(
        "Unggah rekaman suara motor",
        type=["wav", "flac", "ogg"]
    )

    if uploaded_file is not None:

        st.audio(uploaded_file)

        try:

            audio, sample_rate = sf.read(
                io.BytesIO(uploaded_file.getvalue()),
                dtype="float64"
            )

            duration = len(audio) / sample_rate

            result = analyze_audio(
                audio,
                sample_rate
            )

            st.success("Analisis audio berhasil.")

            st.divider()

            # RINGKASAN
            st.subheader("Ringkasan Pengukuran")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Durasi",
                f"{duration:.2f} s"
            )

            c2.metric(
                "RMS",
                f"{result['rms']:.4f}"
            )

            c3.metric(
                "Spectral Entropy",
                f"{result['entropy']:.4f}"
            )

            c4.metric(
                "Frekuensi Dominan",
                f"{result['peak_frequency']:.1f} Hz"
            )

            # STATUS
            st.subheader("Hasil Deteksi")

            st.markdown(
                f"""
                <div class="{result['status_class']}">
                    <h3 style="margin:0;">{result['status']}</h3>
                    <p style="margin:5px 0 0 0;">
                        {result['description']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write(
                f"Skor Fuzzy Inference: **{result['score']:.4f}**"
            )

            st.progress(result["score"])

            st.caption(
                "Skor merupakan keluaran sistem fuzzy, bukan "
                "persentase probabilitas kerusakan."
            )

            st.divider()

            # GRAFIK GELOMBANG AUDIO
            st.subheader("Gelombang Audio")
            st.caption("Domain waktu (Time Domain)")

            fig1, ax1 = plt.subplots(figsize=(12, 3.5))

            step = max(1, len(result["audio"]) // 20000)

            ax1.plot(
                result["time_axis"][::step],
                result["audio"][::step],
                linewidth=0.7,
                color="#2677b8"
            )

            ax1.set_xlabel("Waktu (detik)")
            ax1.set_ylabel("Amplitudo")
            ax1.grid(alpha=0.25)

            st.pyplot(fig1)
            plt.close(fig1)

            st.divider()

            # GRAFIK FFT
            st.subheader("Spektrum Frekuensi")
            st.caption("Frequency Domain (FFT)")

            fig2, ax2 = plt.subplots(figsize=(12, 3.5))

            ax2.plot(
                result["fft_frequency"],
                result["fft_amplitude"],
                linewidth=0.8,
                color="#2677b8"
            )

            ax2.set_xlim(0, sample_rate / 2)
            ax2.set_xlabel("Frekuensi (Hz)")
            ax2.set_ylabel("Amplitudo")
            ax2.grid(alpha=0.25)

            st.pyplot(fig2)
            plt.close(fig2)

            st.divider()

            # SPEKTROGRAM
            st.subheader("Spektrogram STFT")
            st.caption("Perubahan frekuensi terhadap waktu")

            fig3, ax3 = plt.subplots(figsize=(12, 4.5))

            magnitude_db = 20 * np.log10(
                result["magnitude"] + 1e-10
            )

            plot = ax3.pcolormesh(
                result["times"],
                result["freqs"],
                magnitude_db,
                shading="auto",
                cmap="viridis"
            )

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

            # INFORMASI FILE
            st.subheader("Informasi Rekaman")

            info = {
                "Nama file": uploaded_file.name,
                "Sample rate": f"{sample_rate} Hz",
                "Durasi": f"{duration:.2f} detik",
                "RMS": f"{result['rms']:.5f}",
                "RMS dBFS": f"{result['rms_dbfs']:.2f} dB",
                "Spectral Entropy": f"{result['entropy']:.5f}",
                "Metode klasifikasi": "Fuzzy Inference System Mamdani"
            }

            st.table(info)

        except Exception as error:

            st.error("Gagal memproses audio.")
            st.code(str(error))

    else:

        st.info(
            "Belum ada rekaman audio. Unggah file untuk memulai analisis."
        )


# =====================================================
# TENTANG SISTEM
# =====================================================

elif menu == "Tentang Sistem":

    st.subheader("Tentang Aplikasi")

    st.write(
        """
        Pendeteksi Anomali Motor merupakan aplikasi untuk menganalisis
        karakteristik suara motor listrik dan mengidentifikasi indikasi
        kondisi tidak normal berdasarkan fitur sinyal audio.
        """
    )

    st.markdown("### Metode yang digunakan")

    st.markdown(
        """
        **1. FFT (Fast Fourier Transform)**

        Mengubah sinyal audio dari domain waktu ke domain frekuensi.

        **2. STFT (Short-Time Fourier Transform)**

        Menampilkan perubahan kandungan frekuensi terhadap waktu.

        **3. RMS (Root Mean Square)**

        Mengukur tingkat energi sinyal audio.

        **4. Spectral Entropy**

        Mengukur tingkat penyebaran energi pada spektrum frekuensi.

        **5. Fuzzy Inference System Mamdani**

        Mengolah nilai spectral entropy dan RMS melalui aturan fuzzy,
        kemudian menghasilkan skor menggunakan metode centroid.
        """
    )

    st.markdown("### Kategori keluaran")

    st.write("- NORMAL: skor di bawah 0,38")
    st.write("- ANOMALI SEDANG: skor 0,38 sampai kurang dari 0,68")
    st.write("- ANOMALI: skor 0,68 atau lebih")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    '<div class="footer">'
    'Pendeteksi Anomali Motor | Motor Condition Monitoring'
    '</div>',
    unsafe_allow_html=True
)
