# Deteksi Anomali Audio Motor Listrik

Aplikasi Streamlit untuk analisis file WAV dengan STFT, spectral entropy, RMS, dan fuzzy inference.

## Jalankan di komputer (Windows)

1. Instal Python 3.10 atau lebih baru.
2. Ekstrak folder proyek.
3. Buka folder ini di VS Code.
4. Buka Terminal VS Code, lalu jalankan:

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

5. Browser akan membuka alamat lokal Streamlit.

## Terbitkan secara online

1. Buat akun atau masuk ke https://github.com/
2. Buat repository baru, misalnya `deteksi-anomali-motor`.
3. Unggah `app.py`, `requirements.txt`, dan `README.md` ke repository tersebut.
4. Masuk ke https://share.streamlit.io/ menggunakan akun GitHub.
5. Pilih **Create app**, pilih repository, branch `main`, dan file utama `app.py`.
6. Klik **Deploy**. Tunggu proses instalasi selesai.
7. Streamlit akan memberikan URL publik `*.streamlit.app` yang dapat dibuka dari HP dan laptop.

## Dataset

Sumber dataset pada spesifikasi proyek: https://zenodo.org/records/3678171 (ToyADMOS).
Aplikasi menerima file WAV yang diunggah pengguna. Pastikan subset dan label audio sesuai dengan tujuan eksperimen.

## Catatan metodologi

Ini adalah prototipe berbasis aturan fuzzy awal, bukan model yang sudah divalidasi. Membership function, aturan, dan ambang alarm perlu dikalibrasi menggunakan data normal/anomali berlabel. Hasil tidak mengidentifikasi jenis kerusakan fisik motor.
