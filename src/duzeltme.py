"""Ana kelimeyi son kez kontrol eder: tek satır olarak tekrar okur ve eksik ü/ö/ş/ç işaretlerini ekler.

Tesseract MEB yazı tipindeki noktaları ve çengelleri sık kaçırıyor. Kural sadece işaret ekler, silmez.
"""
import cv2
import numpy as np
import pytesseract

from src.postprocess import metin_temizle, turkce_kelimeye_benziyor

_KENAR = 25
_HEDEF_BOY = 70  # kesilen kelime bu yüksekliğe getirilir

# harf: (yeni harf, üstünde gereken nokta sayısı)
_UST_NOKTA = {"u": ("ü", 2), "o": ("ö", 2), "ı": ("i", 1), "U": ("Ü", 2), "O": ("Ö", 2), "I": ("İ", 1),
              "g": ("ğ", 1), "G": ("Ğ", 1)}
_ALT_NOKTA = {"s": "ş", "c": "ç", "S": "Ş", "C": "Ç"}


def _cerceve(goruntu: np.ndarray) -> np.ndarray:
    return cv2.copyMakeBorder(goruntu, _KENAR, _KENAR, _KENAR, _KENAR, cv2.BORDER_CONSTANT, value=255)


def _tek_satir_oku(kesit: np.ndarray):
    """Kesiti tek satır olarak okur; tek ve Türkçe'ye benzeyen bir kelime çıkarsa (kelime, güven)."""
    v = pytesseract.image_to_data(_cerceve(kesit), lang="tur", config="--psm 7",
                                  output_type=pytesseract.Output.DICT)
    parcalar = []
    for t, c in zip(v["text"], v["conf"]):
        try:
            c = float(c)
        except (TypeError, ValueError):
            continue
        if t.strip() and c >= 0:
            parcalar.append((metin_temizle(t).replace(" ", ""), c))
    if len(parcalar) != 1:
        return None
    metin, guven = parcalar[0]
    return (metin, guven) if turkce_kelimeye_benziyor(metin) else None


def _noktalari_ekle(kesit: np.ndarray, kelime: str) -> str:
    """Harflerin üstünde/altında ayrı küçük lekeler varsa eksik Türkçe işaretini ekler."""
    satirlar = pytesseract.image_to_boxes(_cerceve(kesit), lang="tur", config="--psm 7").strip().splitlines()
    harfler = []
    for satir in satirlar:
        p = satir.split()
        if len(p) >= 5:
            x0, x1 = int(p[1]), int(p[3])
            harfler.append((x0 - _KENAR, x1 - _KENAR))  # çerçeve payını geri çıkar
    if len(harfler) != len(kelime):
        return kelime  # harf eşleşmesi kurulamıyorsa dokunma

    n, _, ist, mrk = cv2.connectedComponentsWithStats(255 - kesit, connectivity=8)
    yeni = list(kelime)
    for i, (x0, x1) in enumerate(harfler):
        hc = kelime[i]
        if hc not in _UST_NOKTA and hc not in _ALT_NOKTA:
            continue
        hw = max(x1 - x0, 1)
        # bu harfin hizasındaki lekeler; en büyüğü harfin gövdesi
        hizadaki = [j for j in range(1, n) if x0 - 0.15 * hw <= mrk[j][0] <= x1 + 0.15 * hw]
        if not hizadaki:
            continue
        govde = max(hizadaki, key=lambda j: ist[j][cv2.CC_STAT_AREA])
        g_ust = ist[govde][cv2.CC_STAT_TOP]
        g_boy = ist[govde][cv2.CC_STAT_HEIGHT]
        g_alt = g_ust + g_boy
        ust = alt = 0
        for j in hizadaki:
            if j == govde or ist[j][cv2.CC_STAT_HEIGHT] > 0.45 * g_boy \
                    or ist[j][cv2.CC_STAT_AREA] < 0.01 * ist[govde][cv2.CC_STAT_AREA]:
                continue
            if mrk[j][1] < g_ust:
                ust += 1
            elif mrk[j][1] > g_alt:
                alt += 1
        if hc in _UST_NOKTA and ust >= _UST_NOKTA[hc][1]:
            yeni[i] = _UST_NOKTA[hc][0]
        elif hc in _ALT_NOKTA and alt >= 1:
            yeni[i] = _ALT_NOKTA[hc]
    return "".join(yeni)


def ana_kelimeleri_duzelt(kelimeler: list[dict], maske: np.ndarray, oran: float = 0.45) -> None:
    """Büyük yazılmış (ana) kelimeleri yerinde düzeltir."""
    if not kelimeler:
        return
    en_buyuk = max(k["h"] for k in kelimeler)
    for k in kelimeler:
        if k["h"] < oran * en_buyuk:
            continue
        x, y, w, h = k["x"], k["y"], k["w"], k["h"]
        pay = int(0.6 * h)  # noktalar/çengeller kesilmesin
        kesit = maske[max(0, y - pay): y + h + pay, max(0, x - pay): x + w + pay]
        if kesit.size == 0:
            continue
        olcek = _HEDEF_BOY / max(h, 1)
        kesit = cv2.resize(kesit, None, fx=olcek, fy=olcek,
                           interpolation=cv2.INTER_AREA if olcek < 1 else cv2.INTER_CUBIC)
        _, kesit = cv2.threshold(kesit, 127, 255, cv2.THRESH_BINARY)

        ikinci = _tek_satir_oku(kesit)
        if ikinci and ikinci[1] > k["guven"]:
            k["kelime"], k["guven"] = ikinci
        k["kelime"] = _noktalari_ekle(kesit, k["kelime"])