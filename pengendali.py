"""Pengendali ekspresi: hasil model SER -> pose -> servo.

Dua thread:
    inferensi  tiap jendela audio:
               probabilitas model -> EMA (peredam) -> skor 5 ekspresi -> pose emosi
    servo      25x per detik: pose emosi + lirik mata & toleh kepala acak -> kirim

Lirik/toleh acak punya thread sendiri karena harus bergerak pelan dan mulus,
termasuk saat thread inferensi sedang sibuk menebak (bisa ~1 dtk di CPU kecil).
"""

from __future__ import annotations

import logging
import math
import queue
import random
import threading
import time
from typing import Optional

import numpy as np

import pose
from konfigurasi import CONF_THRESHOLD, SMOOTH_ALPHA
from model_emosi import PengenalEmosi
from pipeline import AKHIR
from servo import PengirimServo

log = logging.getLogger("ser.pengendali")

IDLE_SEC = 2.5
"""Tanpa tebakan baru selama ini, pose emosi dikembalikan ke netral."""

SERVO_HZ = 25
"""Laju tulis ke servo. Cukup rapat agar gerak pelan terlihat mulus, tidak patah-patah."""

GERAK_ACAK: dict[str, tuple[float, float, tuple[float, float]]] = {
    # gerakan:  (rentang, kecepatan rata-rata, lama diam min..maks)
    "mata x": (6.0, 3.0, (1.0, 4.0)),
    "kepala x": (6.0, 1.5, (2.0, 6.0)),
}
"""Lirik mata dan toleh kepala acak, ditambahkan di atas pose emosi.

- rentang     sudut tujuan dipilih acak di -rentang..rentang (skala -10..10)
- kecepatan   satuan per detik; 6 satuan pada 1,5/dtk = 4 dtk sekali toleh
- lama diam   detik diam di tiap posisi sebelum memilih tujuan baru
Kecilkan kecepatan agar lebih pelan, kecilkan rentang agar lebih sempit.
Isi {} untuk mematikan gerak acak."""

BOBOT_EKSPRESI: dict[str, float] = {"sedih": 1.8, "netral": 0.7}
"""Koreksi skor per ekspresi sebelum dinormalkan ulang.

Model dilatih pada akting dan menggabungkan 'calm' + 'neutral' ke netral, jadi
bicara pelan/datar yang sebenarnya sedih hampir selalu jatuh ke netral. Bobot
ini menggeser keputusan ke arah sedih. Heuristik, bukan hasil pengukuran:
kalau terlalu sering salah sedih, turunkan 1.8; kalau masih kurang, naikkan."""


class GerakAcak:
    """Satu gerakan yang pindah pelan ke sudut acak, diam sebentar, lalu pindah lagi.

    Perpindahan memakai kurva kosinus (ease-in-out): mulai pelan, cepat di
    tengah, melambat sebelum berhenti — tidak menyentak di awal/akhir.
    Nilai dihitung dari waktu, jadi tetap mulus walau dipanggil tidak teratur.
    """

    def __init__(self, rentang: float, kecepatan: float, diam: tuple[float, float]) -> None:
        self.rentang = rentang
        self.kecepatan = kecepatan
        self.diam = diam
        sekarang = time.monotonic()
        self._dari = self._ke = 0.0  # mulai dari tengah
        self._mulai = sekarang  # waktu gerak terakhir dimulai
        self._durasi = 0.0  # lama gerak terakhir
        self._berikutnya = sekarang + random.uniform(*diam)  # waktu gerak berikutnya

    def nilai(self, sekarang: float) -> float:
        """Posisi pada waktu `sekarang` (time.monotonic)."""
        if sekarang >= self._berikutnya:  # habis diam: pilih tujuan baru
            self._dari = self._ke
            self._ke = random.uniform(-self.rentang, self.rentang)
            self._mulai = sekarang
            self._durasi = max(0.5, abs(self._ke - self._dari) / self.kecepatan)
            self._berikutnya = sekarang + self._durasi + random.uniform(*self.diam)
        if self._durasi <= 0:
            return self._ke
        t = min(1.0, (sekarang - self._mulai) / self._durasi)
        return self._dari + (self._ke - self._dari) * (1 - math.cos(math.pi * t)) / 2


class PengendaliEkspresi:
    """Mengubah jendela audio jadi pose dan mengirimnya ke `servo`.

    `loop` dijalankan di thread inferensi; ia sendiri menyalakan thread servo.
    """

    def __init__(
        self,
        servo: PengirimServo,
        ambang: float = CONF_THRESHOLD,
        alpha: float = SMOOTH_ALPHA,
    ) -> None:
        self.servo = servo
        self.ambang = ambang  # di bawah ini pose memudar ke netral
        self.alpha = alpha  # bobot tebakan baru pada peredam EMA
        self.ema: Optional[np.ndarray] = None  # probabilitas label, sudah diperhalus
        self.pose = dict(pose.NETRAL)  # pose emosi terakhir (tanpa gerak acak)
        self.waktu_tebakan = time.monotonic()
        self.acak = {dof: GerakAcak(*param) for dof, param in GERAK_ACAK.items()}
        self._kunci = threading.Lock()  # self.pose ditulis thread inferensi, dibaca thread servo

    def loop(
        self,
        pengenal: PengenalEmosi,
        antrian_segmen: queue.Queue,
        berhenti: threading.Event,
    ) -> None:
        """Konsumsi jendela audio sampai `berhenti` atau sentinel None."""
        penggerak = threading.Thread(target=self._loop_servo, args=(berhenti,), daemon=True, name="servo")
        penggerak.start()
        try:
            while not berhenti.is_set():
                try:
                    item = antrian_segmen.get(timeout=0.2)
                except queue.Empty:
                    self._saat_diam()
                    continue
                if item is None:  # sinyal shutdown
                    break
                if isinstance(item, str) and item == AKHIR:
                    self.ema = None  # frasa baru dinilai segar
                    continue
                self._proses(pengenal, item)
        finally:
            penggerak.join(timeout=1.0)

    def _loop_servo(self, berhenti: threading.Event) -> None:
        """Thread servo: pose emosi + gerak acak, dikirim SERVO_HZ kali per detik.

        Servo hanya ditulis kalau tick berubah, dan `kirim` juga yang mencoba
        ulang saat PCA9685 putus, jadi aman dipanggil serapat ini.
        """
        while not berhenti.wait(1.0 / SERVO_HZ):
            sekarang = time.monotonic()
            with self._kunci:
                p = dict(self.pose)
            for dof, gerak in self.acak.items():
                lo, hi = pose.BATAS[dof]
                p[dof] = min(float(hi), max(float(lo), p[dof] + gerak.nilai(sekarang)))
            self.servo.kirim(p)

    def _proses(self, pengenal: PengenalEmosi, audio: np.ndarray) -> None:
        """Satu jendela audio -> satu pose emosi baru."""
        try:
            probs = pengenal.probabilitas(audio)
        except Exception as exc:  # jangan sampai thread mati gara-gara 1 jendela
            log.error("Inferensi gagal: %s", exc)
            return

        self.ema = probs if self.ema is None else (1.0 - self.alpha) * self.ema + self.alpha * probs
        skor = self._skor_ekspresi(self.ema, pengenal.peta)
        baru = pose.hitung_pose(skor, self.ambang)
        with self._kunci:
            self.pose = baru
        self.waktu_tebakan = time.monotonic()

        log.debug("label mentah: %s", {pengenal.labels[i]: round(float(v), 2) for i, v in enumerate(self.ema)})
        log.debug("skor: %s | pose: %s", {e: round(s, 2) for e, s in skor.items()}, pose.format_pose(baru))

    def _saat_diam(self) -> None:
        """Antrean kosong: kembali ke netral kalau sudah lama tidak ada tebakan."""
        if time.monotonic() - self.waktu_tebakan > IDLE_SEC:
            with self._kunci:
                self.pose = dict(pose.NETRAL)

    @staticmethod
    def _skor_ekspresi(probs: np.ndarray, peta: list[str]) -> dict[str, float]:
        """Jumlahkan probabilitas label serumpun jadi skor per ekspresi (total = 1)."""
        skor: dict[str, float] = {}
        for i, p in enumerate(probs):
            skor[peta[i]] = skor.get(peta[i], 0.0) + float(p)
        skor = {e: v * BOBOT_EKSPRESI.get(e, 1.0) for e, v in skor.items()}
        total = sum(skor.values()) or 1.0
        return {e: v / total for e, v in skor.items()}
