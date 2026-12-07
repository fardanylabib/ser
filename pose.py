"""Tabel pose wajah (9 gerakan -> 12 servo) dan blend skor ekspresi jadi pose.

Skor TIDAK dipakai memilih satu ekspresi pemenang, melainkan mem-blend pose.
Tiap ekspresi punya pose penuh, dan pose akhir = jumlah pose berbobot skor,
dikalikan gerbang keyakinan:

    pose = gate(conf) * sum( skor[e] * POSE_PENUH[e] )

Konsekuensinya output kontinu: ragu antara dua ekspresi menghasilkan wajah
campuran, bukan lompatan; makin yakin modelnya, makin penuh amplitudo pose.
Ini pendekatan interpolasi kontinu ala robot sosial (Kismet, MIT), dengan tabel
pose per-ekspresi yang mengikuti FACS (Facial Action Coding System).

Ada dua lapis:
    9 GERAKAN (DOF)  yang dihitung dari emosi, skala -10..10, 0 = netral
    12 SERVO         tiap gerakan dibagikan ke servo yang sesuai (lihat SERVO)

Gerakan (kiri/kanan = dari sudut pandang robot):
    mata x         -10 melirik kiri .. 10 kanan
    buka mata      -10 merem .. 10 melotot
    mata y         -10 melirik bawah .. 10 atas
    sudut mata     -10 V terbalik/sedih (ujung luar turun) .. 10 V/marah (ujung dalam turun)
    mulut x        -10 menguncup .. 10 melebar (senyum)
    mulut y          0 mingkem .. 10 menganga
    kepala x       -10 menoleh kiri .. 10 kanan
    kepala miring  -10 miring ke kiri .. 10 ke kanan (telinga mendekati bahu)
    kepala y       -10 menunduk/mengangguk .. 10 mendongak
"""

from __future__ import annotations

DOF = (
    "mata x",
    "buka mata",
    "mata y",
    "sudut mata",
    "mulut x",
    "mulut y",
    "kepala x",
    "kepala miring",
    "kepala y",
)
"""Gerakan yang dihitung dari emosi."""

NETRAL: dict[str, float] = {dof: 0.0 for dof in DOF}
"""Pose netral (semua gerakan 0)."""

BATAS: dict[str, tuple[int, int]] = {dof: (-10, 10) for dof in DOF}
BATAS["mulut y"] = (0, 10)  # mulut tidak bisa "lebih tertutup" dari mingkem

SERVO: tuple[tuple[str, str], ...] = (
    ("mata kiri x", "mata x"),
    ("mata kanan x", "mata x"),
    ("kelopak kiri", "buka mata"),
    ("kelopak kanan", "buka mata"),
    ("mata kiri y", "mata y"),
    ("mata kanan y", "mata y"),
    ("sudut mata", "sudut mata"),
    ("mulut x", "mulut x"),
    ("mulut y", "mulut y"),
    ("kepala x", "kepala x"),
    ("kepala miring", "kepala miring"),
    ("kepala y", "kepala y"),
)
"""12 servo, urutannya = nomor channel PCA9685 (servo pertama di channel 0).
Tiap entri: (nama servo, gerakan sumbernya). Servo kiri dan kanan mendapat nilai
sama; arah servo yang terpasang berlawanan dibalik lewat KALIBRASI di servo.py."""

# Pose penuh tiap ekspresi (amplitudo saat model yakin 100%). Wajah mengikuti
# kombinasi Action Unit FACS untuk tiap emosi dasar:
#   senyum : AU6+12  -> pipi naik menyipitkan mata, mulut melebar
#   sedih  : AU1+15  -> mata sayu, ujung dalam alis naik (Λ), mulut menyempit
#   marah  : AU4+5+23-> alis mengernyit (V), mata melotot, bibir terkatup rapat
#   kaget  : AU1+2+5+26 -> mata terbuka penuh, rahang jatuh, mulut "O"
# Kepala mengikuti AU kepala FACS: sedih menunduk (AU54), kaget mendongak/mundur
# (AU53), marah dagu sedikit turun, senyum sedikit mendongak + memiringkan kepala.
# `mata y`, `sudut mata` dan semua nilai kepala adalah TEBAKAN, bukan hasil
# pengukuran. `mata x` dan `kepala x` sengaja 0: keduanya digerakkan acak pelan
# oleh pengendali.py (GERAK_ACAK), ditambahkan di atas pose emosi.
# Ini titik awal yang wajar, bukan angka keramat — silakan tuning ke mekanikmu.
#                 mata  buka  mata  sudut mulut mulut kpl   kpl   kpl
#                 x     mata  y     mata  x     y     x     miring y
POSE_PENUH: dict[str, dict[str, float]] = {
    "netral": dict(zip(DOF, (0, 0, 0, 0, 0, 0, 0, 0, 0))),
    "senyum": dict(zip(DOF, (0, -3, 1, 0, 8, 3, 0, 3, 1))),
    "sedih": dict(zip(DOF, (0, -4, -3, -5, -4, 0, 0, 0, -4))),
    "marah": dict(zip(DOF, (0, 4, -1, 6, -5, 1, 0, 0, -2))),
    "kaget": dict(zip(DOF, (0, 8, 3, 0, -2, 7, 0, 0, 3))),
}

GATE_PENUH = 0.85
"""Skor pemenang saat amplitudo pose mencapai 100%. Di antara ambang bawah
(--threshold) dan nilai ini, amplitudo naik linier — wajah "fade in" mengikuti
keyakinan model, tidak langsung full."""


def hitung_pose(skor: dict[str, float], ambang: float) -> dict[str, float]:
    """Blend skor ekspresi jadi satu pose (9 gerakan).

    Bobot blend = distribusi skor itu sendiri (jumlahnya 1), jadi keraguan
    antara dua ekspresi menghasilkan pose campuran. `gate` menekan amplitudo
    ke netral saat model bingung (skor tertinggi rendah = distribusi datar).
    """
    maks = max(skor.values())
    rentang = max(0.05, GATE_PENUH - ambang)  # jaga-jaga --threshold aneh
    gate = min(1.0, max(0.0, (maks - ambang) / rentang))

    pose = {}
    for dof in DOF:
        nilai = gate * sum(s * POSE_PENUH[e][dof] for e, s in skor.items())
        lo, hi = BATAS[dof]
        pose[dof] = min(float(hi), max(float(lo), nilai))
    return pose


def format_pose(pose: dict[str, float]) -> str:
    """Susun baris teks, mis. 'mata x 0; buka mata -3; mata y 1; ...'."""
    return "; ".join(f"{dof} {round(pose[dof])}" for dof in DOF)
