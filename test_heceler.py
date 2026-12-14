"""Heceleme doğruluğunu ve Emel'in sesini ölçer.

Kullanım: python test_heceler.py            (sesleri ses_testi/ klasörüne yazar)
          python test_heceler.py --dinle    (her kelimeyi okur, anlaşılır mı diye sorar)
Kendi listen için proje klasörüne kelimeler.txt koy, her satır: kelebek;ke-le-bek
"""
import csv
import sys
import time
import wave
from pathlib import Path

import numpy as np

from src import syllable_tts as tts
from src.postprocess import tr_kucuk

# Hecelemesi bilinen deneme kelimeleri (Türkçe harfler, çift ünsüz, büyük harf içerenler dahil)
VARSAYILAN = [
    ("elma", "el-ma"), ("anne", "an-ne"), ("nane", "na-ne"), ("baba", "ba-ba"),
    ("su", "su"), ("at", "at"), ("ev", "ev"), ("kedi", "ke-di"), ("köpek", "kö-pek"),
    ("ağaç", "a-ğaç"), ("ayakkabı", "a-yak-ka-bı"), ("kelebek", "ke-le-bek"),
    ("öğretmen", "öğ-ret-men"), ("çiçek", "çi-çek"), ("şemsiye", "şem-si-ye"),
    ("ışık", "ı-şık"), ("üzüm", "ü-züm"), ("ördek", "ör-dek"), ("kitap", "ki-tap"),
    ("okul", "o-kul"), ("araba", "a-ra-ba"), ("yıldız", "yıl-dız"), ("saat", "sa-at"),
    ("türkçe", "türk-çe"), ("kırmızı", "kır-mı-zı"), ("tavşan", "tav-şan"),
    ("domates", "do-ma-tes"), ("portakal", "por-ta-kal"), ("ıspanak", "ıs-pa-nak"),
    ("çocuk", "ço-cuk"), ("dondurma", "don-dur-ma"), ("kalem", "ka-lem"),
    ("güneş", "gü-neş"), ("bulut", "bu-lut"), ("uçurtma", "u-çurt-ma"),
    ("İNEK", "İ-NEK"), ("KARTI", "KAR-TI"),
]
SES_KLASORU = Path("ses_testi")


def kelime_listesi() -> list[tuple[str, str]]:
    dosya = Path("kelimeler.txt")
    if not dosya.exists():
        return VARSAYILAN
    liste = []
    for satir in dosya.read_text(encoding="utf-8").splitlines():
        if not satir.strip():
            continue
        kelime, _, beklenen = satir.partition(";")
        liste.append((kelime.strip(), beklenen.strip()))
    return liste


def ses_dizisi(heceler: list[str], kelime: str):
    """Uygulamanın çalacağı sesin aynısı: hece + boşluk + hece ... + bekleme + tam kelime."""
    parcalar, sr = [], None
    for i, h in enumerate(heceler):
        ses, sr = tts._kirpilmis_ses(tr_kucuk(h))
        parcalar.append(ses)
        if i < len(heceler) - 1:
            parcalar.append(tts._sessizlik(sr, tts.HECE_ARASI_SN))
    kelime_ses, sr = tts._kirpilmis_ses(tr_kucuk(kelime))
    parcalar += [tts._sessizlik(sr, tts.KELIME_ONCESI_BEKLEME_SN), kelime_ses]
    return np.concatenate(parcalar), sr


def wav_yaz(yol: Path, ornekler: np.ndarray, sr: int) -> None:
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(ornekler.astype(np.int16).tobytes())


def main() -> None:
    dinle = "--dinle" in sys.argv
    liste = kelime_listesi()
    SES_KLASORU.mkdir(exist_ok=True)
    satirlar = []
    heceleme_dogru = heceleme_bilinen = 0
    anlasilir = cevaplanan = 0

    print(f"{len(liste)} kelime test ediliyor"
          f"{' (dinleme modu: her kelimeden sonra cevap ver)' if dinle else ''}\n")

    for no, (kelime, beklenen) in enumerate(liste, start=1):
        # Heceleme
        heceler = tts.hecelere_ayir(kelime)
        bulunan = "-".join(heceler)
        if beklenen:
            heceleme_bilinen += 1
            dogru_mu = bulunan == beklenen
            heceleme_dogru += dogru_mu
            heceleme_durum = "DOĞRU" if dogru_mu else "YANLIŞ"
        else:
            heceleme_durum = "?"

        # Ses (ilk seferde internetten iner, sonra önbellekten gelir)
        t = time.time()
        try:
            ornekler, sr = ses_dizisi(heceler, kelime)
            hazirlama = f"{time.time() - t:.2f}"
            dosya = SES_KLASORU / f"{no:02d}_{tr_kucuk(kelime)}.wav"
            wav_yaz(dosya, ornekler, sr)
        except Exception as hata:
            print(f"  {kelime}: ses hazırlanamadı ({hata})")
            ornekler, hazirlama = None, "HATA"

        isaret = {"DOĞRU": "+", "YANLIŞ": "X", "?": " "}[heceleme_durum]
        ek = f"  (beklenen {beklenen})" if heceleme_durum == "YANLIŞ" else ""
        print(f"{isaret} {no:2d}. {kelime:10s} {bulunan:14s}{ek}  ses: {hazirlama} sn")

        # Kulak testi
        cevap, notu = "", ""
        if dinle and ornekler is not None:
            while True:
                tts.sesli_oku(kelime, heceler)
                cevap = input("     Anlaşılır mı? [e]vet / [h]ayır / [t]ekrar dinle / [q] bitir: ").strip().lower()
                if cevap != "t":
                    break
            if cevap == "q":
                satirlar.append([no, kelime, beklenen, bulunan, heceleme_durum, hazirlama, "", ""])
                break
            if cevap == "h":
                notu = input("     Ne sorunlu? (örn. 2. hece kesik, ğ yanlış): ").strip()
            if cevap in ("e", "h"):
                cevaplanan += 1
                anlasilir += cevap == "e"

        satirlar.append([no, kelime, beklenen, bulunan, heceleme_durum, hazirlama,
                         {"e": "EVET", "h": "HAYIR"}.get(cevap, ""), notu])

    with open("ses_testi.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["no", "kelime", "beklenen_heceleme", "bulunan_heceleme", "heceleme",
                    "ses_hazirlama_sn", "anlasilir_mi", "not"])
        w.writerows(satirlar)

    print("\n=== ÖZET ===")
    if heceleme_bilinen:
        print(f"Heceleme doğruluğu: {heceleme_dogru}/{heceleme_bilinen} "
              f"= {100 * heceleme_dogru / heceleme_bilinen:.0f}%")
    if cevaplanan:
        print(f"Anlaşılır bulunan:  {anlasilir}/{cevaplanan} = {100 * anlasilir / cevaplanan:.0f}%")
    print("Ayrıntılar: ses_testi.csv")
    if not dinle:
        print(f"Sesleri dinlemek için: {SES_KLASORU}/ klasöründeki .wav dosyaları "
              f"(ya da 'python test_heceler.py --dinle')")


if __name__ == "__main__":
    main()