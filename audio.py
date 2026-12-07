"""Penangkapan audio dari mic (non-blocking) + resample ke 16 kHz."""

from __future__ import annotations

import logging
import queue
from collections import deque
from typing import Any, Callable, Optional, Union

import numpy as np

from konfigurasi import SAMPLE_RATE

log = logging.getLogger("ser.audio")

SPEAKER_BUFFER_SEC = 0.5
"""Batas audio yang boleh menumpuk menunggu diputar speaker (lihat PemutarSpeaker)."""


class PemutarSpeaker:
    """Putar ulang audio mic ke speaker, mis. speaker Bluetooth lewat PulseAudio/PipeWire.

    Callback mic hanya `append` blok ke deque, dan callback speaker hanya
    `popleft`. Keduanya thread-safe dan tidak pernah menunggu. Jam mic dan
    speaker tidak pernah persis sama:
      - speaker lebih lambat: deque penuh, dan blok terlama terbuang otomatis
        (`maxlen`), jadi jeda tidak terus bertambah;
      - speaker lebih cepat: deque kosong, dan speaker memutar hening satu blok.
    """

    def __init__(
        self, device: Union[int, str], samplerate: int, blocksize: int, gain: float
    ) -> None:
        import sounddevice as sd

        self._gain = gain
        self._blok: deque[np.ndarray] = deque(
            maxlen=max(1, round(SPEAKER_BUFFER_SEC * samplerate / blocksize))
        )
        self.stream = sd.OutputStream(
            device=device,
            channels=1,
            samplerate=samplerate,
            dtype="float32",
            # Ukuran blok sama dengan mic, jadi satu blok mic = satu panggilan callback.
            blocksize=blocksize,
            # Buffer besar: callback ini butuh GIL, yang kadang sedang dipegang thread
            # inferensi. Buffer tipis = suara putus-putus di speaker.
            latency="high",
            callback=self._callback,
        )
        self.nama = sd.query_devices(self.stream.device)["name"]

    def kirim(self, blok: np.ndarray) -> None:
        """Dipanggil dari callback mic. Tidak pernah menunggu."""
        self._blok.append(blok)

    def _callback(self, outdata: np.ndarray, frames: int, waktu: Any, status: Any) -> None:
        if status:
            log.debug("Status speaker: %s", status)
        try:
            blok = self._blok.popleft()
        except IndexError:  # mic belum mengirim blok baru: putar hening
            outdata.fill(0)
            return
        n = min(frames, len(blok))
        outdata[:n, 0] = terapkan_gain(blok[:n], self._gain)
        outdata[n:] = 0


class PenangkapAudio:
    """Buka input stream sounddevice dan lempar blok audio ke antrian.

    Callback sengaja dibuat sangat ringan (hanya copy + put) agar tidak pernah
    mem-block PortAudio. Resample dan VAD dikerjakan di thread lain. Kalau
    `pemutar` diisi, blok yang sama juga diteruskan ke speaker.
    """

    def __init__(self, device: Optional[int], antrian: queue.Queue) -> None:
        import sounddevice as sd

        self._sd = sd
        self._antrian = antrian
        self.device = device
        self.pemutar: Optional[PemutarSpeaker] = None
        self.samplerate = self._pilih_samplerate(device)
        self.blocksize = int(self.samplerate * 0.032)
        self.stream = sd.InputStream(
            device=device,
            channels=1,
            samplerate=self.samplerate,
            dtype="float32",
            blocksize=self.blocksize,
            # Buffer PortAudio dibuat besar. Default "low" terlalu tipis untuk mic USB
            # di Raspberry Pi: sedikit telat membaca saja sudah "input overflow" dan
            # audio bolong. Imbalannya hanya jeda tangkap sekian puluh ms.
            latency="high",
            callback=self._callback,
        )

    def _pilih_samplerate(self, device: Optional[int]) -> int:
        """Pakai 16 kHz kalau device sanggup; kalau tidak, pakai rate bawaannya."""
        try:
            self._sd.check_input_settings(
                device=device, channels=1, samplerate=SAMPLE_RATE, dtype="float32"
            )
            return SAMPLE_RATE
        except Exception:
            info = self._sd.query_devices(device, "input")
            rate = int(info["default_samplerate"])
            log.info("Device tidak mendukung 16 kHz, memakai %d Hz + resample.", rate)
            return rate

    def _callback(self, indata: np.ndarray, frames: int, waktu: Any, status: Any) -> None:
        if status:
            log.debug("Status stream: %s", status)
        blok = indata[:, 0].copy()
        self._antrian.put(blok)
        if self.pemutar is not None:
            self.pemutar.kirim(blok)

    def __enter__(self) -> "PenangkapAudio":
        if self.pemutar is not None:
            self.pemutar.stream.start()
        self.stream.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stream.stop()
        self.stream.close()
        if self.pemutar is not None:
            self.pemutar.stream.stop()
            self.pemutar.stream.close()


def terapkan_gain(blok: np.ndarray, gain: float) -> np.ndarray:
    """Kalikan amplitudo dengan `gain` lalu potong ke [-1, 1] (gain 1.0 = tidak diubah).

    Untuk mic yang levelnya kecil padahal gain ALSA sudah maksimum.
    """
    if gain == 1.0:
        return blok
    return np.clip(blok * gain, -1.0, 1.0)


def buat_resampler(rate_sumber: int) -> Callable[[np.ndarray], np.ndarray]:
    """Kembalikan fungsi resample ke 16 kHz (identitas kalau rate sudah pas)."""
    if rate_sumber == SAMPLE_RATE:
        return lambda blok: blok

    import torch
    import torchaudio.transforms as T

    # Kernel filter dihitung SEKALI di sini. `torchaudio.functional.resample`
    # menghitung ulang kernel di tiap panggilan; untuk blok 32 ms (31x/detik)
    # itu ~8x lebih lambat dan di Raspberry Pi bisa membuat pembacaan mic
    # tertinggal (log "input overflow"). Hasil audionya sama.
    pengubah = T.Resample(rate_sumber, SAMPLE_RATE)

    def resample(blok: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return pengubah(torch.from_numpy(blok).unsqueeze(0)).squeeze(0).numpy()

    return resample
