"""Fotoğraftan kelime okuma: birkaç aday görüntü dener, en iyi puanlı sonucu seçer."""
import time

import cv2
import numpy as np

from src.preprocess import (
    kart_adaylari, boyutlandir, yazi_maskesi, yazi_boyunu_ayarla, egimi_duzelt,
)
from src.ocr_reader import metin_ve_kutu_oku
from src.duzeltme import ana_kelimeleri_duzelt, en_buyuk_yaziyi_oku

# sadece koyu yazı denenir; açık yazı modu kartlarda yanlış sonuç veriyordu
YAZI_TIPLERI = (True,)

_DONUSLER = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def _puan(kelimeler: list[dict], goruntu_boyu: int) -> float:
    """Emin, uzun ve büyük yazılmış kelimeler daha çok puan alır (küçük başlıklar kazanmasın)."""
    return sum(
        (k["guven"] / 100.0) ** 2 * len(k["kelime"]) * (k["h"] / goruntu_boyu)
        for k in kelimeler
    )


def _cop_mu(kelimeler: list[dict]) -> bool:
    """Sonucun yarısından fazlası 1-2 harfli parçalardansa bu aday gürültüdür."""
    if len(kelimeler) < 3:
        return False
    kisa = sum(1 for k in kelimeler if len(k["kelime"]) <= 2)
    return kisa / len(kelimeler) > 0.5


def _yeterince_iyi(kelimeler: list[dict]) -> bool:
    return any(k["guven"] >= 85 and len(k["kelime"]) >= 2 for k in kelimeler)


def _donuk_sonuc_guvenilir(kelimeler: list[dict]) -> bool:
    """Döndürülmüş sonuçta en az 3 harfli, emin okunmuş bir kelime olmalı."""
    return any(len(k["kelime"]) >= 3 and k["guven"] >= 85 for k in kelimeler)


def _adayi_oku(bolge: np.ndarray, koyu: bool, donus: int, min_guven: float):
    """Bir bölgeyi verilen yön ve yazı tipinde okur: (puan, kelimeler, renkli görüntü, maske)."""
    dondurulmus = bolge if _DONUSLER[donus] is None else cv2.rotate(bolge, _DONUSLER[donus])
    maske = yazi_maskesi(dondurulmus, koyu_yazi=koyu)
    renkli, olcek = yazi_boyunu_ayarla(dondurulmus, maske)
    if olcek != 1.0:
        maske = yazi_maskesi(renkli, koyu_yazi=koyu)
    renkli, maske, _ = egimi_duzelt(renkli, maske)

    kelimeler = metin_ve_kutu_oku(maske, min_guven=min_guven)
    if _cop_mu(kelimeler):
        return -1.0, [], renkli, maske
    return _puan(kelimeler, maske.shape[0]), kelimeler, renkli, maske


def kelimeleri_oku(
    goruntu: np.ndarray,
    min_guven: float = 55.0,
    donus_dene: bool = True,
    zaman_siniri_sn: float = 5.0,
) -> dict:
    """Fotoğraftaki kelimeleri okur ve en yüksek puanlı adayı döndürür.

    Önce tüm fotoğraf ve bulunan kartlar düz hâlde denenir; sonuç emin değilse döndürülerek de denenir.
    Dönen sözlükte: kelimeler (okuma sırasına göre), goruntu (kutu çizmek için), aday (hangi deneme kazandı).
    """
    if goruntu is None or goruntu.size == 0:
        raise ValueError("Geçerli bir görüntü verilmedi.")

    baslangic = time.time()
    bolgeler = [("tum_foto", boyutlandir(goruntu, 1400))]
    bolgeler += [(f"kart{i + 1}", boyutlandir(k, 1400)) for i, k in enumerate(kart_adaylari(goruntu))]

    en_iyi = {"puan": -1.0, "kelimeler": [], "goruntu": bolgeler[0][1], "aday": "yok"}
    en_iyi_bolge = None  # (ad, bölge, koyu)
    duz_maskeler = []  # tek kelime denemesinde tekrar kullanmak için

    def dene(ad, bolge, koyu, donus):
        nonlocal en_iyi, en_iyi_bolge
        puan, kelimeler, renkli, maske = _adayi_oku(bolge, koyu, donus, min_guven)
        if donus == 0:
            duz_maskeler.append((ad, koyu, renkli, maske))
        if donus != 0 and not _donuk_sonuc_guvenilir(kelimeler):
            return  # ters çevrilmiş kısa heceler başka hecelere benzer ("pa" -> "ed"); kabul etme
        if puan > en_iyi["puan"]:
            en_iyi = {
                "puan": puan,
                "kelimeler": kelimeler,
                "goruntu": renkli,
                "maske": maske,
                "aday": f"{ad}, {'koyu' if koyu else 'açık'} yazı, {donus}°",
            }
            if donus == 0:
                en_iyi_bolge = (ad, bolge, koyu)

    # Düz hâlde tüm adaylar
    for ad, bolge in bolgeler:
        for koyu in YAZI_TIPLERI:
            dene(ad, bolge, koyu, 0)

    # hiçbir şey okunamadıysa en büyük yazıyı tek kelime olarak oku
    kesitten_okundu = False
    if not en_iyi["kelimeler"]:
        for ad, koyu, renkli, maske in duz_maskeler:
            kelime = en_buyuk_yaziyi_oku(maske)
            if kelime is None:
                continue
            puan = _puan([kelime], maske.shape[0])
            if puan > en_iyi["puan"]:
                en_iyi = {
                    "puan": puan,
                    "kelimeler": [kelime],
                    "goruntu": renkli,
                    "maske": maske,
                    "aday": f"{ad}, {'koyu' if koyu else 'açık'} yazı, tek kelime kesiti",
                }
                kesitten_okundu = True

    if donus_dene and not kesitten_okundu and not _yeterince_iyi(en_iyi["kelimeler"]):
        if en_iyi["kelimeler"] and en_iyi_bolge is not None:
            # Sadece en iyi bölge döndürülür (telefon yan/ters tutulduysa diye)
            ad, bolge, koyu = en_iyi_bolge
            for donus in (90, 180, 270):
                if time.time() - baslangic > zaman_siniri_sn:
                    break
                dene(ad, bolge, koyu, donus)
        else:
            # Düz hâlde hiçbir şey yok: hepsini döndürerek dene (süre sınırıyla)
            for donus in (90, 180, 270):
                for ad, bolge in bolgeler:
                    for koyu in YAZI_TIPLERI:
                        if time.time() - baslangic > zaman_siniri_sn:
                            break
                        dene(ad, bolge, koyu, donus)
                if _yeterince_iyi(en_iyi["kelimeler"]):
                    break

    # Ana kelimeyi tekrar oku ve eksik Türkçe işaretlerini ekle
    if en_iyi["kelimeler"] and en_iyi.get("maske") is not None:
        ana_kelimeleri_duzelt(en_iyi["kelimeler"], en_iyi["maske"])

    en_iyi["kelimeler"] = _okuma_sirasina_koy(en_iyi["kelimeler"])
    return en_iyi


def _okuma_sirasina_koy(kelimeler: list[dict]) -> list[dict]:
    """Kelimeleri satırlara ayırır: yukarıdan aşağıya, her satırda soldan sağa."""
    satirlar: list[list[dict]] = []
    for k in sorted(kelimeler, key=lambda k: k["y"] + k["h"] / 2):
        merkez = k["y"] + k["h"] / 2
        if satirlar:
            son = satirlar[-1]
            son_merkez = sum(s["y"] + s["h"] / 2 for s in son) / len(son)
            if abs(merkez - son_merkez) < 0.5 * max(k["h"], min(s["h"] for s in son)):
                son.append(k)
                continue
        satirlar.append([k])
    return [k for satir in satirlar for k in sorted(satir, key=lambda k: k["x"])]


def ana_kelimeleri_sec(kelimeler: list[dict], oran: float = 0.45) -> list[dict]:
    """En büyük yazının %45'inden küçük kelimeleri (başlık vb.) atar.

    Karttaki başlıklar genelde asıl kelimenin 1/4'ü kadardır; küçük harfli kelimeler ise %60'ın altına düşmez.
    """
    if not kelimeler:
        return []
    en_buyuk = max(k["h"] for k in kelimeler)
    return [k for k in kelimeler if k["h"] >= oran * en_buyuk]