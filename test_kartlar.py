"""Kart fotoğraflarında okuma doğruluğunu ölçer.

Fotoğrafları kart_fotograflari/ klasörüne koy; dosya adı karttaki kelime olsun (elma_1.jpg, ağaç_2.jpg).
Kullanım: python test_kartlar.py  [klasör]
Çıktı: kart_test_sonuc.csv ve kart_test_sonuc/ (hatalı okunanların kutulu görüntüleri)
"""
import csv
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.okuyucu import kelimeleri_oku, ana_kelimeleri_sec
from src.ocr_reader import kutulari_ciz
from src.postprocess import tr_kucuk

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SONUC_KLASORU = Path("kart_test_sonuc")


def beklenen_kelime(dosya: Path) -> str:
    """Beklenen kelime = dosya adının başındaki harfler (elma_2.jpg -> elma)."""
    eslesme = re.match(r"[a-zA-ZçğıöşüÇĞİÖŞÜâîûÂÎÛ]+", dosya.stem)
    return tr_kucuk(eslesme.group(0)) if eslesme else ""


def goruntu_oku(dosya: Path):
    """Türkçe karakterli yollarda da çalışır (cv2.imread Windows'ta 'ğ, ü, ş' içeren yolu açamaz)."""
    veri = np.fromfile(str(dosya), dtype=np.uint8)
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)


def goruntu_yaz(dosya: Path, goruntu) -> None:
    ok, kodlu = cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        kodlu.tofile(str(dosya))


def main(klasor: str) -> None:
    klasor = Path(klasor)
    if not klasor.is_dir():
        print(f"'{klasor}' klasörü bulunamadı. Kart fotoğraflarını bu klasöre koy (dosya adı = kelime).")
        return

    heic = sorted(p.name for p in klasor.iterdir() if p.suffix.lower() in {".heic", ".heif"})
    if heic:
        print(f"UYARI: {len(heic)} HEIC fotoğraf atlandı ({', '.join(heic[:3])}...). OpenCV bunları okuyamaz.\n"
              "iPhone: Ayarlar > Kamera > Formatlar > 'En Uyumlu' seç ya da fotoğrafları JPG olarak aktar.\n")

    dosyalar = sorted(p for p in klasor.iterdir() if p.suffix.lower() in UZANTILAR)
    if not dosyalar:
        print(f"'{klasor}' içinde fotoğraf yok (.jpg/.png).")
        return

    SONUC_KLASORU.mkdir(exist_ok=True)
    satirlar, sureler = [], []
    sayac = {"DOĞRU": 0, "YANLIŞ OKUMA": 0, "OKUNAMADI": 0, "AÇILAMADI": 0}

    for dosya in dosyalar:
        beklenen = beklenen_kelime(dosya)
        goruntu = goruntu_oku(dosya)
        if goruntu is None:
            sayac["AÇILAMADI"] += 1
            satirlar.append([dosya.name, beklenen, "AÇILAMADI", "", "", "", ""])
            print(f"  {dosya.name:28s} AÇILAMADI")
            continue

        t = time.time()
        sonuc = kelimeleri_oku(goruntu)
        sure = time.time() - t
        sureler.append(sure)

        ana = [tr_kucuk(k["kelime"]) for k in ana_kelimeleri_sec(sonuc["kelimeler"])]
        tum = [tr_kucuk(k["kelime"]) for k in sonuc["kelimeler"]]

        if ana == [beklenen]:
            durum = "DOĞRU"
        elif not ana:
            durum = "OKUNAMADI"      # çocuğa "tekrar çek" denir: zararsız
        else:
            durum = "YANLIŞ OKUMA"   # çocuğa yanlış kelime okunur: en kötü durum
        sayac[durum] += 1

        if durum != "DOĞRU":
            goruntu_yaz(SONUC_KLASORU / f"{durum.replace(' ', '_')}_{dosya.stem}.jpg",
                        kutulari_ciz(sonuc["goruntu"], sonuc["kelimeler"]))

        satirlar.append([dosya.name, beklenen, durum, " ".join(ana), " ".join(tum),
                         f"{sure:.2f}", sonuc["aday"]])
        isaret = "+" if durum == "DOĞRU" else "X"
        print(f"{isaret} {dosya.name:28s} beklenen: {beklenen:12s} okunan: {' '.join(ana) or '-':15s} {sure:.1f} sn")

    with open("kart_test_sonuc.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["dosya", "beklenen", "durum", "cocuga_okunan", "tum_okunanlar", "sure_sn", "secilen_aday"])
        w.writerows(satirlar)

    toplam = sum(sayac.values())
    okunan = toplam - sayac["AÇILAMADI"]
    print("\n=== ÖZET ===")
    print(f"Fotoğraf sayısı: {toplam}")
    for durum in ("DOĞRU", "YANLIŞ OKUMA", "OKUNAMADI", "AÇILAMADI"):
        if sayac[durum] or durum != "AÇILAMADI":
            print(f"  {durum:13s} {sayac[durum]:3d}  ({100 * sayac[durum] / max(okunan, 1):.0f}%)")
    if sureler:
        s = sorted(sureler)
        print(f"Süre: ortalama {sum(s) / len(s):.1f} sn | ortanca {s[len(s) // 2]:.1f} sn | en yavaş {s[-1]:.1f} sn")
    print(f"Ayrıntılar: kart_test_sonuc.csv | Hatalı olanların görüntüleri: {SONUC_KLASORU}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "kart_fotograflari")