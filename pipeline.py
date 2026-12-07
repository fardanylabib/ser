"""Pipeline: mic -> resample 16 kHz -> Silero VAD -> jendela ucapan -> thread inferensi.

    mic -> callback sounddevice -> antrian audio
        -> resample ke 16 kHz -> Silero VAD (ada ucapan / tidak)
        -> jendela geser tiap `hop` detik selama ada ucapan -> antrian segmen
        -> thread inferensi (`loop_fn`, mis. PengendaliEkspresi.loop)
    (opsional) callback sounddevice -> speaker (`--speaker`, mis. speaker Bluetooth)

Pipeline tidak tahu apa yang dilakukan dengan hasil inferensi; itu urusan `loop_fn`.
`args` adalah hasil argparse dari main.py; yang dipakai: device, speaker, gain,
model, threads, vad_threshold, window, hop.
"""

from __future__ import annotations

import argparse
import logging
import queue
import threading
from typing import Any, Callable, Optional

import numpy as np

from audio import PemutarSpeaker, PenangkapAudio, buat_resampler, terapkan_gain
from konfigurasi import SAMPLE_RATE, VAD_FRAME
from model_emosi import PengenalEmosi
from vad import SegmenterVAD

log = logging.getLogger("ser.pipeline")

AKHIR = "akhir"
"""Penanda di antrian segmen: frasa sudah berhenti."""


def kirim_terbaru(antrian: queue.Queue, item: Any) -> None:
    """Masukkan item; kalau antrian penuh, buang yang terlama.

    Untuk realtime, tebakan basi tidak ada gunanya — lebih baik dibuang daripada
    membuat output tertinggal makin jauh di belakang suara yang sedang berjalan.
    """
    while True:
        try:
            antrian.put_nowait(item)
            return
        except queue.Full:
            try:
                antrian.get_nowait()
            except queue.Empty:
                pass


def buka_mic(args: argparse.Namespace, antrian: queue.Queue) -> Optional[PenangkapAudio]:
    """Buka mic, plus speaker kalau `--speaker` diisi; None (dan catat error) kalau gagal."""
    try:
        penangkap = PenangkapAudio(args.device, antrian)
    except Exception as exc:
        log.error("Gagal membuka mic: %s", exc)
        log.error("Cek daftar device dengan: python main.py --list-devices")
        return None

    if args.speaker is None:
        return penangkap
    try:
        penangkap.pemutar = PemutarSpeaker(
            args.speaker, penangkap.samplerate, penangkap.blocksize, args.gain
        )
    except Exception as exc:
        penangkap.stream.close()
        log.error("Gagal membuka speaker %r: %s", args.speaker, exc)
        log.error(
            "Speaker Bluetooth diputar lewat PulseAudio/PipeWire: pakai --speaker pulse "
            "(lihat README bagian Speaker Bluetooth)."
        )
        return None
    log.info("Audio mic diteruskan ke speaker: %s", penangkap.pemutar.nama)
    return penangkap


def uji_rms(args: argparse.Namespace) -> int:
    """Mode uji: cetak level RMS mic supaya jelas audio benar-benar masuk."""
    antrian_audio: queue.Queue = queue.Queue()
    penangkap = buka_mic(args, antrian_audio)
    if penangkap is None:
        return 1

    print(
        f"[rms] device={penangkap.device} samplerate={penangkap.samplerate} Hz"
        "  (Ctrl+C untuk berhenti)",
        flush=True,
    )
    try:
        with penangkap:
            while True:
                try:
                    blok = antrian_audio.get(timeout=0.5)
                except queue.Empty:
                    continue
                blok = terapkan_gain(blok, args.gain)
                rms = float(np.sqrt(np.mean(np.square(blok))))
                bar = "#" * min(50, int(rms * 400))
                print(f"\rrms {rms:.4f} |{bar:<50}|", end="", flush=True)
    except KeyboardInterrupt:
        print("\n[berhenti]", flush=True)
    return 0


def jalankan(
    args: argparse.Namespace,
    loop_fn: Callable[[PengenalEmosi, queue.Queue, threading.Event], None],
) -> int:
    """Jalankan sampai Ctrl+C. `loop_fn(pengenal, antrian_segmen, berhenti)` jalan di thread inferensi."""
    antrian_audio: queue.Queue = queue.Queue()
    # Antrian sengaja pendek: kalau inferensi tertinggal, lebih baik jendela lama
    # dibuang (lihat `kirim_terbaru`) daripada output makin telat dari suaranya.
    antrian_segmen: queue.Queue = queue.Queue(maxsize=2)
    berhenti = threading.Event()

    # --- buka mic dulu, biar error device ketahuan sebelum download model ---
    penangkap = buka_mic(args, antrian_audio)
    if penangkap is None:
        return 1
    resample = buat_resampler(penangkap.samplerate)

    # Batasi thread PyTorch SEBELUM VAD/model dimuat, supaya inferensi tidak
    # memakan semua core dan membuat audio ke speaker tersendat.
    import torch

    torch.set_num_threads(args.threads)
    log.debug("PyTorch memakai %d thread.", torch.get_num_threads())

    # --- VAD ---
    try:
        from silero_vad import VADIterator, load_silero_vad

        vad = VADIterator(
            load_silero_vad(),
            sampling_rate=SAMPLE_RATE,
            threshold=args.vad_threshold,
            min_silence_duration_ms=400,
        )
    except Exception as exc:
        log.error("Gagal memuat Silero VAD: %s", exc)
        return 1

    # --- model emosi ---
    try:
        pengenal = PengenalEmosi(args.model)
    except Exception as exc:
        log.error("Gagal memuat model emosi: %s", exc)
        log.error("Butuh koneksi internet saat pertama kali (download ke cache HF).")
        return 1

    pekerja = threading.Thread(
        target=loop_fn,
        args=(pengenal, antrian_segmen, berhenti),
        daemon=True,
        name="inferensi",
    )
    pekerja.start()

    segmenter = SegmenterVAD(vad, window_sec=args.window, hop_sec=args.hop)
    sisa = np.empty(0, dtype=np.float32)

    print("[listening...]  (Ctrl+C untuk berhenti)", flush=True)

    try:
        with penangkap:
            while True:
                try:
                    blok = antrian_audio.get(timeout=0.5)
                except queue.Empty:
                    continue

                sisa = np.concatenate([sisa, terapkan_gain(resample(blok), args.gain)])

                # Proses per frame 512 sampel sesuai kebutuhan Silero VAD.
                while len(sisa) >= VAD_FRAME:
                    frame, sisa = sisa[:VAD_FRAME], sisa[VAD_FRAME:]
                    mulai, audio, selesai = segmenter.proses(frame)

                    if mulai:
                        print("\U0001f399  speech detected", flush=True)
                    if audio is not None:
                        kirim_terbaru(antrian_segmen, audio)
                    if selesai:
                        kirim_terbaru(antrian_segmen, AKHIR)
    except KeyboardInterrupt:
        print("\n[berhenti]", flush=True)
    finally:
        berhenti.set()
        # Sentinel agar thread inferensi tidak menunggu sampai timeout.
        kirim_terbaru(antrian_segmen, None)
        pekerja.join(timeout=2.0)
        vad.reset_states()

    return 0
