# SER Terminal

Dengarkan ucapan dari mic, lalu gerakkan **servo wajah** robot sesuai emosinya. Emosi ucapan dideteksi dengan *Speech Emotion Recognition*, diterjemahkan ke 5 ekspresi (senyum, netral, sedih, marah, kaget), lalu jadi pose untuk 12 servo (wajah + leher) yang ditulis langsung ke PCA9685 lewat I2C. Dirancang untuk **Raspberry Pi**. Tidak ada GUI; tanpa servo, pose dicetak ke terminal.

```
Raspberry Pi (mic → VAD → wav2vec2 → pose) --I2C--> PCA9685 --> servo
```

Tidak ada mikrokontroler perantara: Pi menulis register PCA9685 sendiri (inisialisasi, 50 Hz, konversi nilai ke pulsa servo, kalibrasi) lewat `/dev/i2c-1`. Lihat [Pemasangan Hardware](#pemasangan-hardware-raspberry-pi).

## Cara Kerja

```
mic → callback sounddevice → antrian audio
                              │
                     resample ke 16 kHz
                              │
                     Silero VAD (deteksi ada/tidaknya ucapan)
                              │
                     jendela geser: 1.5 dtk terakhir, tiap 0.3 dtk
                              │
                     antrian → thread inferensi
                              │
                     wav2vec2 SER → probabilitas label emosi
                              │
                     agregasi label → skor 5 ekspresi (+ EMA)
                              │
                     blend pose emosi (9 gerakan)
                              │
                     thread servo, 25×/dtk: + lirik mata & toleh kepala acak
                              │
                     12 servo → PCA9685 (I2C)
```

Capture audio non-blocking: callback mic hanya menyalin blok ke antrian, sementara VAD dan inferensi dikerjakan di luar callback. Selama VAD bilang masih ada ucapan, tiap 0.3 detik model menilai 1.5 detik audio terakhir — jadi pose diperbarui selagi orang bicara, bukan menunggu kalimat selesai. Kalau inferensi tertinggal, jendela lama **dibuang** dan hanya yang terbaru dipakai. Dengan `--speaker`, callback mic juga meneruskan blok yang sama ke speaker (lihat [Speaker Bluetooth](#speaker-bluetooth)).

## Struktur Kode

| File | Isi |
| --- | --- |
| `main.py` | Perakit: baca opsi CLI, pilih tujuan pose, jalankan pipeline |
| `pipeline.py` | `jalankan()`: mic → resample → VAD → thread inferensi; `uji_rms()` untuk tes mic |
| `audio.py` | `PenangkapAudio` (sounddevice, non-blocking), `PemutarSpeaker` (teruskan suara mic ke speaker) + resampler |
| `vad.py` | `SegmenterVAD`: Silero VAD → jendela ucapan |
| `model_emosi.py` | `PengenalEmosi` (wav2vec2 HuggingFace) + peta label → ekspresi |
| `pose.py` | Tabel pose (9 gerakan → 12 servo) + blend skor → pose |
| `pengendali.py` | `PengendaliEkspresi`: model → skor → pose → servo |
| `servo.py` | `PengirimServo`: I2C ke PCA9685 (tanpa `--i2c-bus` = cetak pose ke terminal) |
| `konfigurasi.py` | Konstanta bersama (sample rate, ambang, jendela, dst.) |

Hanya tujuh class, masing-masing menyimpan state: `PenangkapAudio` (stream mic), `PemutarSpeaker` (stream speaker + penyangga blok), `SegmenterVAD` (buffer ucapan), `PengenalEmosi` (model), `PengendaliEkspresi` (EMA dan pose emosi terakhir), `GerakAcak` (posisi lirik/toleh acak), dan `PengirimServo` (bus I2C). Selebihnya fungsi biasa. Ada tiga thread: utama (mic + VAD), inferensi (model → pose emosi), dan servo (25×/dtk menggabungkan pose emosi dengan gerak acak lalu menulis ke PCA9685). Thread servo terpisah agar gerak pelan tetap mulus walau model sedang sibuk menebak.

## Install

Butuh Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Di Linux, `sounddevice` butuh PortAudio:

```bash
sudo apt install libportaudio2
```

**Raspberry Pi (Raspberry Pi OS / Debian 12+):** `pip` global diblokir, jadi venv di atas wajib. Aktifkan I2C dan beri izin akses:

```bash
sudo raspi-config nonint do_i2c 0        # atau: raspi-config -> Interface Options -> I2C
sudo usermod -aG i2c,audio $USER         # lalu logout/login
sudo apt install -y i2c-tools
```

Pi dengan RAM ~1 GB sebaiknya diberi swap 1 GB (model + PyTorch memakan ±600 MB):

```bash
sudo dphys-swapfile swapoff
sudo sed -i 's/^CONF_SWAPSIZE=.*/CONF_SWAPSIZE=1024/' /etc/dphys-swapfile
sudo dphys-swapfile setup && sudo dphys-swapfile swapon
```

Jalan pertama kali butuh koneksi internet untuk mengunduh model (~360 MB, disimpan di cache HuggingFace `~/.cache/huggingface`). Setelah itu bisa offline — kalau HuggingFace tidak bisa dihubungi, program otomatis jatuh ke cache lokal.

## Jalankan

```bash
python main.py --i2c-bus 1                           # Raspberry Pi: gerakkan servo via PCA9685
python main.py                                       # tanpa servo: cetak pose ke terminal
```

Opsi:

| Opsi | Fungsi |
| --- | --- |
| `--i2c-bus N` | Nomor bus I2C (`1` = `/dev/i2c-1`, pin GPIO2/GPIO3). Kosong = hanya cetak pose |
| `--list-devices` | Tampilkan semua device audio beserta index-nya |
| `--device N` | Pilih mic tertentu berdasarkan index |
| `--speaker pulse` | Teruskan suara mic ke speaker (index atau nama device). Untuk speaker Bluetooth pakai `pulse`, lihat [Speaker Bluetooth](#speaker-bluetooth). Kosong = tidak diteruskan |
| `--gain 1.0` | Penguat amplitudo mic. Naikkan (mis. `4`) kalau mic terlalu pelan padahal gain ALSA sudah maksimum |
| `--rms` | Mode uji: cetak level mic saja, tanpa VAD/model/servo |
| `--threshold 0.4` | Ambang bawah gerbang keyakinan; di bawahnya pose memudar ke netral |
| `--vad-threshold 0.5` | Sensitivitas VAD (kecil = lebih sensitif) |
| `--hop 0.3` | Jarak antar-tebakan, detik. Kecil = lebih responsif, lebih berat |
| `--window 1.5` | Panjang audio yang dinilai tiap tebakan, detik |
| `--smooth 0.4` | Bobot tebakan baru, 0–1. `1.0` = tanpa smoothing (paling gesit tapi goyah) |
| `--model ID` | Ganti model SER dari HuggingFace |
| `--threads 4` | Jumlah thread PyTorch. Kecilkan kalau audio ke speaker tersendat saat model menebak |
| `--verbose` | Log detail (skor ekspresi dan pose tiap jendela) |

## Speaker Bluetooth

Suara yang masuk ke mic bisa diteruskan apa adanya ke speaker Bluetooth dengan `--speaker pulse`. Program tetap memakai **satu** aliran mic: blok audio yang sama masuk ke VAD/model dan ke speaker, jadi tidak ada dua program berebut mic.

```
mic → callback sounddevice ─┬→ antrian → resample → VAD → model → servo
                            └→ speaker: ALSA "pulse" → PulseAudio/PipeWire → Bluetooth (A2DP)
```

ALSA saja tidak bisa memutar ke Bluetooth; perlu audio server (PulseAudio atau PipeWire) yang menjembatani BlueZ. Program membuka device ALSA `pulse`, yang memutar ke **sink default** audio server, jadi speaker Bluetooth cukup dijadikan sink default. Langkah di bawah untuk Debian/Ubuntu (termasuk image Orange Pi).

**1. Pasang paket.** Cek dulu apakah sudah ada audio server:

```bash
pactl info | grep "Server Name"    # "pulseaudio" atau "PulseAudio (on PipeWire ...)"
```

Kalau perintah tidak ditemukan / tidak ada server, pasang PulseAudio:

```bash
sudo apt install -y bluez pulseaudio pulseaudio-module-bluetooth pulseaudio-utils libasound2-plugins
```

Kalau ternyata sudah PipeWire, cukup tambah dukungan Bluetooth-nya (jangan pasang `pulseaudio`, bentrok):

```bash
sudo apt install -y bluez pipewire-pulse wireplumber libspa-0.2-bluetooth pulseaudio-utils libasound2-plugins
```

`libasound2-plugins` menyediakan device ALSA `pulse` yang dibuka program. Lalu:

```bash
sudo usermod -aG bluetooth,audio $USER   # lalu logout/login
sudo systemctl enable --now bluetooth
bluetoothctl show                        # harus ada "Controller ..." dengan "Powered: yes"
```

Kalau `bluetoothctl show` tidak menampilkan controller, board tidak punya Bluetooth bawaan atau driver-nya belum aktif di image tersebut. Cek manual board, atau pakai dongle Bluetooth USB.

**2. Pair speaker (sekali saja).** Nyalakan speaker dalam mode pairing:

```bash
bluetoothctl
power on
agent on
default-agent
scan on                       # tunggu nama speaker muncul, catat MAC-nya
scan off
pair AA:BB:CC:DD:EE:FF
trust AA:BB:CC:DD:EE:FF       # supaya tersambung ulang otomatis berikutnya
connect AA:BB:CC:DD:EE:FF
quit
```

**3. Jadikan speaker sink default:**

```bash
pactl list short sinks                    # PulseAudio: bluez_sink.AA_BB_..., PipeWire: bluez_output.AA_BB_...
pactl set-default-sink <nama-sink-bluez>  # nama persis dari baris di atas
```

**4. Uji, lalu jalankan:**

```bash
python main.py --list-devices                # harus ada device bernama "pulse"
python main.py --rms --speaker pulse         # bicara ke mic: suara keluar di speaker Bluetooth
python main.py --i2c-bus N --speaker pulse   # program lengkap + suara diteruskan (N = bus I2C)
```

Yang perlu diketahui:

- **Feedback/dengung.** Kalau speaker dekat mic, suara speaker tertangkap mic lagi: bisa berdengung, dan model ikut menilai suara yang keluar dari speaker. Jauhkan speaker atau arahkan membelakangi mic, dan mulai dari volume kecil. `--gain` ikut menaikkan volume yang diteruskan.
- **Suara di speaker telat ratusan milidetik.** Sebagian besar jeda itu berasal dari Bluetooth (A2DP) sendiri, jadi wajar dan bukan bug. Jeda ini tidak memperlambat servo.
- **Kualitas setara suara telepon yang jernih, bukan musik.** Suara diteruskan pada sample rate mic (16 kHz kalau mic mendukung), cukup untuk suara orang.
- **Jangan jalankan dengan `sudo`.** Audio server berjalan per user; root tidak melihat speaker Bluetooth milik user Anda. I2C dan audio cukup lewat grup `i2c`/`audio`/`bluetooth`.

## Ekspresi dan Pose

Lima ekspresi. Label emosi model yang mirip **digabung** ke ekspresi yang sama — probabilitasnya dijumlahkan, jadi keraguan model antara mis. `fearful` dan `surprised` tidak menggoyang wajah:

| Ekspresi | Label emosi yang menyumbang |
| --- | --- |
| senyum | `happy` |
| netral | `calm`, `neutral` |
| sedih | `sad` |
| marah | `angry`, `disgust` |
| kaget | `fearful`, `surprised` |

Label yang tidak dikenal (model custom) otomatis dipetakan ke netral dengan peringatan di log, jadi ganti model tidak membuat program crash.

Skor **tidak** dipakai memilih satu pemenang, melainkan mem-blend pose. Tiap ekspresi punya pose penuh, dan pose akhir = jumlah pose berbobot skor, dikali gerbang keyakinan (`pose = gate × Σ skor × pose_penuh`). Ragu antara dua ekspresi = wajah campuran; makin yakin = amplitudo makin penuh; bingung total = netral. Setelah 2,5 detik tanpa ucapan, pose kembali netral.

Pose dihitung dalam **9 gerakan**, lalu dibagikan ke **12 servo** (servo kiri dan kanan mendapat nilai sama). Kiri/kanan dilihat dari sudut pandang robot:

| Gerakan | Rentang | Arti | Servo (channel PCA9685) |
| --- | --- | --- | --- |
| mata x | -10..10 | -10 melirik kiri, 10 kanan | 0 mata kiri x, 1 mata kanan x |
| buka mata | -10..10 | -10 merem, 0 normal, 10 melotot | 2 kelopak kiri, 3 kelopak kanan |
| mata y | -10..10 | -10 melirik bawah, 10 atas | 4 mata kiri y, 5 mata kanan y |
| sudut mata | -10..10 | -10 V terbalik (sedih), 10 V (marah), dilihat dari depan | 6 sudut mata (satu servo di tengah, dua batang ke kiri-kanan) |
| mulut x | -10..10 | -10 menguncup, 10 melebar (senyum) | 7 mulut x |
| mulut y | 0..10 | 0 mingkem, 10 menganga | 8 mulut y |
| kepala x | -10..10 | -10 menoleh kiri, 10 kanan | 9 kepala x (leher) |
| kepala miring | -10..10 | -10 miring ke kiri, 10 ke kanan | 10 kepala miring (leher) |
| kepala y | -10..10 | -10 menunduk/mengangguk, 10 mendongak | 11 kepala y (leher) |

Tabel pose per-ekspresi ada di `pose.py` (`POSE_PENUH`), disusun mengikuti kombinasi Action Unit **FACS** — itu titik awal yang wajar, silakan tuning ke karakter mekanikmu. Nilai `mata y`, `sudut mata`, dan semua gerakan kepala (sedih menunduk, kaget mendongak, marah dagu turun, senyum memiringkan kepala) adalah **tebakan**, bukan hasil pengukuran. `mata x` dan `kepala x` sengaja 0 untuk semua ekspresi, karena keduanya digerakkan **acak** (lihat di bawah). Bobot koreksi per ekspresi (mis. `sedih` ×1.8 karena model cenderung menaruh bicara pelan di netral) ada di `pengendali.py` (`BOBOT_EKSPRESI`); itu juga heuristik.

**Lirik mata dan toleh kepala acak.** Agar robot tidak terlihat membeku, `mata x` (dua servo bola mata kiri-kanan) dan `kepala x` (servo menoleh) terus berpindah ke sudut acak, diam sebentar, lalu pindah lagi — juga saat tidak ada ucapan. Perpindahannya pelan dengan kurva kosinus (mulai pelan, melambat sebelum berhenti), jadi tidak menyentak. Mata dan kepala bergerak sendiri-sendiri. Gerak acak ditambahkan di atas pose emosi. Atur di `pengendali.py` (`GERAK_ACAK`):

| Gerakan | Rentang | Kecepatan rata-rata | Diam di tiap posisi |
| --- | --- | --- | --- |
| `mata x` | -6..6 | 3 satuan/dtk | 1–4 dtk |
| `kepala x` | -6..6 | 1,5 satuan/dtk (6 satuan ≈ 4 dtk) | 2–6 dtk |

Kecilkan kecepatan agar lebih pelan, kecilkan rentang agar lebih sempit, atau isi `GERAK_ACAK = {}` untuk mematikannya. Sudut sebenarnya tergantung `KALIBRASI`: dengan isi awal, 1 satuan mata ≈ 4,5° dan 1 satuan leher ≈ 2,3° (servo 90° per 1 ms).

## Pemasangan Hardware (Raspberry Pi)

```
Pi pin 1  (3V3)   → PCA9685 VCC      (daya logika chip, BUKAN daya servo)
Pi pin 3  (SDA)   → PCA9685 SDA
Pi pin 5  (SCL)   → PCA9685 SCL
Pi pin 6  (GND)   → PCA9685 GND      (ground harus bersama dengan catu servo)
Catu 5–6 V eksternal → terminal V+ PCA9685 (daya servo)
```

> **Jangan menyuplai servo dari pin 5V Pi.** 12 servo bisa menarik beberapa ampere saat bergerak bersamaan dan akan mereset (atau merusak) Pi. Tiga servo leher memikul kepala, jadi biasanya servo bertorsi besar dengan arus puncak paling tinggi. Pakai catu eksternal yang kuat, dan sambungkan GND-nya ke GND Pi.

Cek PCA9685 terlihat di bus sebelum menjalankan program:

```bash
i2cdetect -y 1        # harus ada "40" (dan "70" = all-call, normal)
```

Yang ditulis program ke PCA9685 (semuanya di [servo.py](servo.py)):

- Sekali saat start: inisialisasi (tidur, `PRESCALE` = 121 untuk 50 Hz, mode keluaran, bangun + auto-increment). Kalau PCA9685 tidak menjawab, program berhenti di awal dengan pesan yang jelas.
- Tiap kali pose berubah: satu transaksi I2C yang menulis 12 channel (0–11) sekaligus (4 byte per channel: `ON_L, ON_H, OFF_L, OFF_H`). Tidak ada pengulangan kalau pose tetap.
- Saat program ditutup (Ctrl+C): semua servo langsung ke netral, termasuk mata dan kepala yang sedang menoleh. Gerakan terakhir ini tidak pelan.
- Servo ke-n dipasang di channel PCA9685 ke-(n-1), sesuai tabel di atas. Alamat I2C default `0x40`.

**Kalibrasi servo** ada di `KALIBRASI` di [servo.py](servo.py): untuk tiap servo, tick PWM pada nilai terendah dan tertinggi. Isi awalnya 205–410 tick (≈1,0–2,0 ms) untuk servo wajah, dan sengaja lebih sempit 256–358 tick (≈1,25–1,75 ms, kira-kira separuh sudutnya) untuk tiga servo leher karena memikul kepala. Semuanya **belum dituning ke mekanikmu**. Sempitkan kalau servo menabrak batas mekanik, dan **tukar kedua angka** kalau servo terpasang berlawanan arah (mis. servo sisi kanan).

- Thread servo memanggil pengiriman 25× per detik, tapi I2C hanya ditulis kalau ada tick yang berubah. Lirik/toleh acak bergerak mulus; pose emosi berubah langsung tanpa interpolasi tiap ~0,3 dtk selama ada ucapan (gerak servo wajah mengikuti kecepatan servonya sendiri).
- Kalau PCA9685 berhenti menjawab (kabel lepas / catu mati), program memberi peringatan sekali, lalu mencoba lagi tiap 2 dtk dan menginisialisasi ulang PCA9685 begitu pulih.
- Tanpa `--i2c-bus`, yang dicetak adalah 9 gerakan, bukan transaksi I2C.

## Model

Default: [`Dpngtm/wav2vec2-emotion-recognition`](https://huggingface.co/Dpngtm/wav2vec2-emotion-recognition), 7 label emosi (`angry`, `calm`, `disgust`, `fearful`, `happy`, `sad`, `surprised` — tanpa `neutral`; bicara datar jatuh ke `calm`, yang di sini dipetakan ke netral).

Alternatif 4 label (`neutral`, `happy`, `angry`, `sad`) yang sudah diuji jalan — ekspresi kaget tidak akan pernah muncul dengannya:

```bash
python main.py --model superb/wav2vec2-base-superb-er
```

> Hindari `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` meski config-nya menjanjikan 8 kelas. Pada `transformers` 5.x bobot classifier head-nya tidak cocok (`classifier.dense`/`classifier.output` versus `classifier.weight`), jadi head-nya di-inisialisasi acak dan prediksinya jadi sampah — tanpa error yang jelas.

## Yang Perlu Diketahui

**Akurasi SER pada bicara spontan rendah — apalagi bahasa Indonesia.** Model ini dilatih pada RAVDESS: rekaman aktor **berbahasa Inggris** yang *memerankan* emosi dengan ekspresi berlebihan dan kalimat seragam. Bicara Indonesia sehari-hari berbeda di dua lapis sekaligus (bahasa lain + spontan, bukan akting), jadi wajar kalau hasilnya terasa tidak nyambung dengan yang Anda rasakan. Pengelompokan ke 5 ekspresi meredam sebagian kekacauannya, tapi tetap perlakukan output sebagai **indikasi kasar**. Cara mengetes yang adil: bicara dengan emosi yang sengaja dilebih-lebihkan seperti sedang akting — itulah domain yang model ini kenal. Jangan dipakai untuk keputusan yang berdampak ke orang.

**Ada jeda sekitar 0,4–1,5 detik sebelum servo bergerak. Ini wajar, bukan bug.** Emosi tidak bisa dinilai dari audio yang terlalu pendek, jadi model baru menebak setelah terkumpul minimal 0.4 detik ucapan. Setelah itu pembaruan mengalir tiap 0.3 detik, dan tebakan awal lebih goyah karena jendela pertama baru berisi ~0.6 detik audio — itu alasan smoothing ada.

**Peredam bekerja berlapis.** (1) penjumlahan probabilitas label serumpun, (2) EMA `--smooth` (pada rekaman uji 15 detik: tanpa smoothing label berganti 7×/27 jendela, di `0.4` jadi 5×, di `0.2` jadi 3×), (3) gerbang keyakinan yang menekan pose ke netral saat model bingung. Jalankan dengan `--verbose` untuk melihat skor di balik tiap pose.

**Model butuh input 16 kHz.** Salah sample rate = hasil ngawur, bukan sekadar kurang akurat. Program mencoba membuka mic langsung di 16 kHz; kalau device tidak mendukung, ia memakai sample rate bawaan device lalu me-resample ke 16 kHz otomatis (`torchaudio`). Jalankan dengan `--verbose` untuk melihat rate mana yang dipakai, dan `--list-devices` untuk memilih mic.

## Troubleshooting

**Tidak ada output sama sekali / mic tidak kedengaran**

Cek dulu audio benar-benar masuk:

```bash
python main.py --rms
```

Bicaralah — angka RMS harus naik (biasanya di atas ~0.01) dan bar bergerak. Kalau tetap 0.0000, mic-nya yang salah, bukan modelnya.

**Salah mic terpilih**

```bash
python main.py --list-devices
python main.py --device 2
```

Index device di sisi input adalah angka di kolom paling kiri. Di macOS, pastikan aplikasi terminal Anda punya izin mikrofon (System Settings → Privacy & Security → Microphone).

**"speech detected" tidak pernah muncul padahal RMS naik**

VAD terlalu ketat untuk mic Anda. Turunkan ambangnya dengan `--vad-threshold 0.3`. Sebaliknya, kalau "speech detected" muncul terus padahal sunyi (mic berisik), naikkan ke `0.6`–`0.7`.

**`/dev/i2c-1 tidak ada`**

I2C belum aktif: `sudo raspi-config nonint do_i2c 0`, lalu reboot.

**`Tidak boleh membuka /dev/i2c-1`**

User belum masuk grup `i2c`: `sudo usermod -aG i2c $USER`, lalu logout/login.

**`PCA9685 (0x40) tidak menjawab`**

Jalankan `i2cdetect -y 1`. Kalau `40` tidak muncul: cek SDA/SCL tidak tertukar, GND bersama, VCC 3,3 V terpasang, dan alamat board tidak diubah lewat jumper (kalau muncul di alamat lain, ubah `ALAMAT_PCA` di `servo.py`).

**Pose tercetak/log normal tapi servo diam**

Hampir selalu catu servo: terminal V+ PCA9685 harus dapat 5–6 V dari catu eksternal. Daya logika dari Pi (VCC) saja tidak cukup menggerakkan servo.

**Terasa kurang responsif**

```bash
python main.py --hop 0.2 --window 1.0 --smooth 0.7
```

Konsekuensinya: tebakan lebih sering tapi lebih goyah, dan CPU lebih sibuk. Kalau inferensi tidak sanggup mengejar hop, program otomatis membuang jendela basi — output tetap terkini, hanya beberapa pembaruan terlewat.

**Pose terlalu gampang berganti**

```bash
python main.py --smooth 0.2 --window 2.0
```

Sebaliknya, kalau pose terlalu lengket, naikkan `--smooth` (mis. `0.7`).

**Gagal membuka mic / `PortAudioError`**

Device sedang dipakai aplikasi lain (Zoom, Meet, perekam), atau index device salah. Tutup aplikasi tersebut lalu ulangi, dan verifikasi index dengan `--list-devices`.

**Device `pulse` tidak ada di `--list-devices` / `Gagal membuka speaker 'pulse'`**

`libasound2-plugins` belum terpasang, atau audio server tidak jalan (cek `pactl info`). Jangan jalankan program dengan `sudo`.

**Suara keluar dari jack/HDMI, bukan dari speaker Bluetooth**

Sink default belum speaker Bluetooth: `pactl list short sinks` lalu `pactl set-default-sink <nama-sink-bluez>`. Kalau speaker sempat putus, sambungkan lagi (`bluetoothctl connect AA:BB:CC:DD:EE:FF`), lalu jalankan ulang program kalau suara tidak pindah sendiri.

**Speaker tersambung, tapi tidak ada sink `bluez_...`**

Modul Bluetooth audio server belum terpasang (`pulseaudio-module-bluetooth` untuk PulseAudio, `libspa-0.2-bluetooth` untuk PipeWire). Setelah memasangnya, restart audio server (`pulseaudio -k`, atau `systemctl --user restart wireplumber pipewire pipewire-pulse`), lalu sambungkan ulang speaker.

**Suara speaker Bluetooth sangat buruk / mono kresek**

Speaker masuk profil headset (HSP/HFP), bukan A2DP: `pactl list short cards`, lalu `pactl set-card-profile <nama-card-bluez> a2dp_sink`.

**Suara di speaker Bluetooth putus-putus**

Bandingkan dulu dengan `--rms` (tanpa VAD/model):

```bash
python main.py --rms --device <mic> --speaker pulse
```

- **Mulus di `--rms`, putus di program lengkap:** CPU direbut model. Pasang `rtkit` agar PipeWire mendapat prioritas realtime (`sudo apt install rtkit`, lalu `systemctl --user restart pipewire pipewire-pulse wireplumber`), dan kecilkan `--threads` (mis. `2`).
- **Putus juga di `--rms`:** kemungkinan besar radio Bluetooth. Pastikan antena board terpasang, dekatkan speaker, dan pindahkan Wi-Fi board ke 5 GHz atau pakai LAN (Wi-Fi 2,4 GHz berebut dengan Bluetooth di chip yang sama).

**Mic gagal dibuka (`Device or resource busy`) setelah PulseAudio/PipeWire terpasang**

Audio server sedang memegang mic. Buka mic lewat audio server juga: `--device` diisi index device `pulse` dari `--list-devices`, lalu pilih mic fisiknya dengan `pactl list short sources` dan `pactl set-default-source <nama>`.

**Inferensi lambat**

Pi tidak punya GPU, jadi semua jalan di CPU. Kalau tebakan tertinggal, longgarkan: `--hop 0.6`. Default CPU-only. GPU dipakai otomatis kalau `torch.cuda.is_available()` bernilai true — tidak wajib, dan tidak perlu konfigurasi apa pun.
