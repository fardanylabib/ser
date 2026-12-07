"""Konstanta bersama untuk pipeline audio -> VAD -> model emosi."""

from __future__ import annotations

SAMPLE_RATE = 16_000
"""Sample rate wajib untuk Silero VAD maupun model wav2vec2."""

VAD_FRAME = 512
"""Silero VAD pada 16 kHz hanya menerima frame tepat 512 sampel (32 ms)."""

MODEL_ID = "Dpngtm/wav2vec2-emotion-recognition"
"""Model SER siap-pakai (dilatih di RAVDESS, 7 kelas — tanpa 'neutral')."""

CONF_THRESHOLD = 0.40
"""Ambang confidence minimal; di bawah ini pose memudar ke netral."""

MIN_SPEECH_SEC = 0.4
"""Audio minimal sebelum model boleh menebak (di bawah ini terlalu pendek)."""

WINDOW_SEC = 1.5
"""Panjang jendela geser: emosi dinilai dari 1.5 detik ucapan terakhir."""

HOP_SEC = 0.3
"""Jarak antar-inferensi. Tebakan diperbarui tiap 0.3 detik selama bicara."""

PREROLL_SEC = 0.3
"""Audio sebelum VAD memicu 'start', supaya awal kata tidak terpotong."""

TORCH_THREADS = 4
"""Jumlah thread PyTorch (VAD + model emosi).

Default PyTorch = semua core. Di board 8 core (mis. RK3588: 4 core besar + 4
core kecil) model jadi memakan seluruh CPU tiap kali menebak, dan audio yang
diteruskan ke speaker Bluetooth ikut tersendat. Empat thread menyisakan core
untuk audio.
"""

SMOOTH_ALPHA = 0.4
"""Bobot tebakan baru saat smoothing. 1.0 = tanpa smoothing, kecil = lebih kalem.

Diukur pada rekaman mic 15 detik: tanpa smoothing label berganti 7x dari 27
tebakan, di 0.4 jadi 5x, di 0.2 jadi 3x. Nilai kecil makin kalem tapi makin
lambat menyusul perubahan emosi yang sungguhan, jadi 0.4 diambil sebagai
kompromi — masih terasa realtime.
"""
