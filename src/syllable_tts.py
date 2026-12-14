import asyncio
import hashlib
import io
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from syllabreak import Syllabreak

from src.postprocess import tr_kucuk

_HECELEYICI = Syllabreak("-")

# Microsoft'un doğal Türkçe sesi (edge-tts). Erkek ses için: "tr-TR-AhmetNeural"
SES = "tr-TR-EmelNeural"
KONUSMA_HIZI = "-15%"            # çocuk için biraz yavaş; "+0%" normal hız
HECE_ARASI_SN = 0.15             # heceler arasındaki sessizlik; daha ayrık okuma için artır
KELIME_ONCESI_BEKLEME_SN = 0.4   # heceler bittikten sonra tam kelimeden önceki sessizlik
ONBELLEK = Path(__file__).resolve().parent.parent / "ses_onbellek"

# Her sesin başındaki/sonundaki sessizliği kırpma ayarları
SON_PAY_MS = 150                 # konuşma bittikten sonra bırakılan pay; artırırsan son daha yumuşak biter
SONME_MS = 80                    # ses sonda bu süre içinde yavaşça kısılır
_BAS_PAY_MS = 30                 # konuşma başlamadan önce bırakılan pay
_GIRIS_MS = 10                   # başta çok kısa yumuşak giriş ("çıt" sesi olmasın)
_CERCEVE_MS = 10                 # ses yüksekliği 10 ms'lik parçalarda ölçülür
_SESSIZLIK_ORANI = 0.04          # en yüksek sesin %4'ünden kısık yerler "sessiz" sayılır


def hecelere_ayir(kelime: str) -> list[str]:
    """Türkçe kelimeyi hecelerine ayırır ve liste olarak döndürür."""
    temiz = kelime.strip()
    if not temiz:
        return []

    # "KARTI" -> "kartı", "İNEK" -> "inek" (Python'un lower()'ı Türkçe I/İ'yi bozar)
    kucuk = tr_kucuk(temiz)
    heceli_metin = _HECELEYICI.syllabify(kucuk, lang="tur")
    parcalar = [p.strip() for p in str(heceli_metin).split("-") if p.strip()]

    if not parcalar:
        parcalar = [kucuk]

    # Orijinal kelimenin büyük/küçük harf yapısını koru (ELMA -> EL, MA)
    if len(temiz) == sum(len(p) for p in parcalar):
        sonuc: list[str] = []
        idx = 0
        for p in parcalar:
            sonuc.append(temiz[idx : idx + len(p)])
            idx += len(p)
        return sonuc

    return parcalar


# --- Ses dosyası (edge-tts) ---
async def _indir(metin: str, hedef: Path) -> None:
    import edge_tts  # pip install edge-tts

    iletisim = edge_tts.Communicate(metin, SES, rate=KONUSMA_HIZI)
    with open(hedef, "wb") as f:
        async for parca in iletisim.stream():
            if parca["type"] == "audio":
                f.write(parca["data"])


def _ses_dosyasi(metin: str) -> Path:
    """Metnin mp3'ünü döndürür; yoksa Microsoft'tan bir kez indirip önbelleğe kaydeder."""
    ONBELLEK.mkdir(exist_ok=True)
    anahtar = hashlib.sha1(f"{SES}|{KONUSMA_HIZI}|{metin}".encode("utf-8")).hexdigest()[:16]
    mp3 = ONBELLEK / f"{anahtar}.mp3"
    if mp3.exists() and mp3.stat().st_size > 0:
        return mp3

    gecici = mp3.with_name(f"{anahtar}_{threading.get_ident()}.tmp")  # aynı anda iki indirme çakışmasın
    try:
        asyncio.run(_indir(metin, gecici))
        if gecici.stat().st_size == 0:
            raise RuntimeError("Boş ses geldi")
        os.replace(gecici, mp3)
    finally:
        if gecici.exists():
            gecici.unlink()  # indirme yarıda kaldıysa bozuk dosya kalmasın
    return mp3


# --- mp3'ü ham sese (PCM) çevirme ---
def _pcm(mp3: Path) -> tuple[np.ndarray, int]:
    """mp3'ü 16 bit mono ham sese çevirir (bir kez; sonucu .wav olarak önbelleğe yazar)."""
    wav = mp3.with_suffix(".wav")
    if wav.exists():
        with wave.open(str(wav), "rb") as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy(), w.getframerate()

    import miniaudio  # pip install miniaudio

    # Dosyayı Python açar: miniaudio Türkçe karakterli yolları ("Masaüstü") açamıyor
    cozulmus = miniaudio.decode(
        mp3.read_bytes(), output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1, sample_rate=24000
    )
    ornekler = np.asarray(cozulmus.samples, dtype=np.int16)
    gecici = wav.with_name(f"{wav.stem}_{threading.get_ident()}.tmp")
    with wave.open(str(gecici), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(cozulmus.sample_rate)
        w.writeframes(ornekler.tobytes())
    os.replace(gecici, wav)
    return ornekler, cozulmus.sample_rate


def _kirpilmis_ses(metin: str) -> tuple[np.ndarray, int]:
    """Metni Emel'e okutur; baştaki/sondaki sessizliği atar, sonu yavaşça söndürür."""
    ornekler, sr = _pcm(_ses_dosyasi(metin))

    # 10 ms'lik parçaların ses yüksekliğine bakarak konuşmanın gerçek başını ve sonunu bul
    n = max(1, sr * _CERCEVE_MS // 1000)
    parcali = ornekler[: len(ornekler) // n * n].astype(np.float32).reshape(-1, n)
    rms = np.sqrt((parcali ** 2).mean(axis=1)) if len(parcali) else np.zeros(1)
    sesli = np.nonzero(rms > max(rms.max() * _SESSIZLIK_ORANI, 1.0))[0]
    if len(sesli) == 0:
        return ornekler, sr

    bas = max(0, sesli[0] * _CERCEVE_MS - _BAS_PAY_MS) * sr // 1000
    son = min(len(ornekler), ((sesli[-1] + 1) * _CERCEVE_MS + SON_PAY_MS) * sr // 1000)
    ses = ornekler[bas:son].astype(np.float32)

    giris = min(len(ses) // 2, sr * _GIRIS_MS // 1000)
    if giris > 0:
        ses[:giris] *= np.linspace(0.0, 1.0, giris)
    sonme = min(len(ses) // 2, sr * SONME_MS // 1000)
    if sonme > 0:
        ses[-sonme:] *= np.linspace(1.0, 0.0, sonme) ** 2  # "n", "m" gibi sesler doğal sönsün
    return ses.astype(np.int16), sr


# --- Çalma ---
def _cal(ornekler: np.ndarray, sr: int, olaylar=None, adim=None) -> None:
    """Ham sesi çalar ve bitene kadar bekler. olaylar listesindeki her (ms, değer) anında adim(değer) çağrılır."""
    if adim and olaylar:
        baslangic = time.perf_counter()

        def zamanlayici():
            for ms, deger in olaylar:
                bekle = baslangic + ms / 1000 - time.perf_counter()
                if bekle > 0:
                    time.sleep(bekle)
                adim(deger)

        threading.Thread(target=zamanlayici, daemon=True).start()

    if os.name != "nt":  # Windows dışı: çalmadan süre kadar bekle (test için)
        print(f"[ses] {len(ornekler) / sr * 1000:.0f} ms çalınıyor, olaylar: {olaylar}")
        time.sleep(len(ornekler) / sr)
        return

    import winsound

    tampon = io.BytesIO()
    with wave.open(tampon, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(ornekler.astype(np.int16).tobytes())
    winsound.PlaySound(tampon.getvalue(), winsound.SND_MEMORY | winsound.SND_NODEFAULT)


def _sessizlik(sr: int, saniye: float) -> np.ndarray:
    return np.zeros(int(sr * max(0.0, saniye)), dtype=np.int16)


# --- Yedek ses: pyttsx3 (internet yoksa) ---
def _yedek_oku(metinler: list[str]) -> None:
    import pyttsx3

    motor = pyttsx3.init()
    motor.setProperty("rate", 130)
    for m in metinler:
        motor.say(m)
        motor.runAndWait()


# --- Dışarıdan çağrılan fonksiyon ---
_HAVUZ = ThreadPoolExecutor(max_workers=6)  # heceler ve kelime aynı anda indirilir


def sesli_oku(
    kelime: str,
    heceler: list[str] | None = None,
    adim=None,
) -> None:
    """Önce heceleri tek tek, sonra tam kelimeyi okur (an … ne … anne).

    adim verilirse her hece başladığında adim(hece_no), tam kelimeden önce adim(-1) çağrılır (ekrandaki vurgu için).
    """
    metin = kelime.strip()
    if not metin:
        return

    hece_listesi = heceler if heceler is not None else hecelere_ayir(metin)
    # Büyük harfli heceler ("TI") kısaltma gibi harf harf okunmasın diye küçük harfle seslendir
    kucuk_heceler = [tr_kucuk(h) for h in hece_listesi]
    kucuk_kelime = tr_kucuk(metin)

    # Hepsini aynı anda iste (aynı metin bir kez indirilir: "süt" hem hece hem kelime)
    isler = {m: _HAVUZ.submit(_kirpilmis_ses, m) for m in dict.fromkeys(kucuk_heceler + [kucuk_kelime])}

    t = time.time()
    try:
        hece_sesleri = [isler[h].result() for h in kucuk_heceler]
    except ImportError:
        print("UYARI: miniaudio kurulu değil. Terminalde 'pip install miniaudio' çalıştır. "
              "Şimdilik yedek sesle okunuyor.")
        if adim:
            adim(-1)
        _yedek_oku(kucuk_heceler + [kucuk_kelime])
        return
    except Exception as hata:
        print(f"UYARI: Emel sesi alınamadı ({hata}). İnternet bağlantısını kontrol et; "
              f"şimdilik yedek sesle okunuyor.")
        if adim:
            adim(-1)
        _yedek_oku(kucuk_heceler + [kucuk_kelime])
        return
    print(f"  [ses] hece sesleri hazır: {time.time() - t:.2f} sn")

    # Heceleri aralarına sessizlik koyarak tek ses yap; her hecenin başladığı anı kaydet
    sr = hece_sesleri[0][1]
    dizi, olaylar, simdi = [], [], 0.0
    for i, (ses, _) in enumerate(hece_sesleri):
        olaylar.append((simdi, i))
        dizi.append(ses)
        simdi += len(ses) / sr * 1000
        if i < len(hece_sesleri) - 1:
            bosluk = _sessizlik(sr, HECE_ARASI_SN)
            dizi.append(bosluk)
            simdi += len(bosluk) / sr * 1000
    _cal(np.concatenate(dizi), sr, olaylar, adim)

    t = time.time()
    try:
        kelime_ses, kelime_sr = isler[kucuk_kelime].result()
    except Exception as hata:
        print(f"UYARI: Tam kelime sesi alınamadı ({hata}); yedek sesle okunuyor.")
        if adim:
            adim(-1)
        _yedek_oku([kucuk_kelime])
        return

    kalan_bekleme = KELIME_ONCESI_BEKLEME_SN - (time.time() - t)
    if kalan_bekleme > 0:
        time.sleep(kalan_bekleme)
    if adim:
        adim(-1)
    _cal(kelime_ses, kelime_sr)