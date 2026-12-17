import os
import cv2
import numpy as np
import pytesseract

from src.postprocess import metin_temizle, turkce_kelimeye_benziyor

# Tesseract'ı bilinen kurulum yerlerinde ara; bulunamazsa PATH'teki "tesseract" kullanılır
_OLASI_YOLLAR = [
    os.environ.get("TESSERACT_CMD", ""),
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]
for _yol in _OLASI_YOLLAR:
    if _yol and os.path.isfile(_yol):
        pytesseract.pytesseract.tesseract_cmd = _yol
        break


def _dil_sec() -> str:
    """tur_meb modeli kuruluysa onu, değilse tur'u kullanır."""
    try:
        diller = pytesseract.get_languages(config="")
    except Exception:
        return "tur"
    return "tur_meb" if "tur_meb" in diller else "tur"


DIL = _dil_sec()

_KENAR = 20  # Tesseract kenara yapışık yazıyı sevmez; beyaz çerçeve payı
_IKI_HARF_MIN_GUVEN = 85.0  # iki harfli sonuçlar için daha yüksek güven eşiği


def metin_ve_kutu_oku(
    islenmis_goruntu: np.ndarray,
    dil: str = DIL,
    psm: int = 11,
    min_guven: float = 55.0,
) -> list[dict]:
    """Kelimeleri, konumlarını ve güven puanlarını döndürür; Türkçeye benzemeyenleri eler.

    psm 11 = "dağınık metin": kartlarda yazılar resmin üstünde/altında ayrı durur.
    """
    girdi = cv2.copyMakeBorder(
        islenmis_goruntu, _KENAR, _KENAR, _KENAR, _KENAR, cv2.BORDER_CONSTANT, value=255
    )
    veri = pytesseract.image_to_data(
        girdi, lang=dil, config=f"--psm {psm}", output_type=pytesseract.Output.DICT
    )

    kelimeler: list[dict] = []
    for i in range(len(veri["text"])):
        ham = veri["text"][i].strip()
        if not ham:
            continue
        try:
            guven = float(veri["conf"][i])
        except (ValueError, TypeError):
            continue
        if guven < min_guven:
            continue

        # Tesseract bazen "at bak" gibi iki kelimeyi tek kutuda verir; ayır
        parcalar = metin_temizle(ham).split()
        toplam_harf = sum(len(p) for p in parcalar) or 1
        x0, w0 = int(veri["left"][i]) - _KENAR, int(veri["width"][i])
        harf_sayac = 0
        for parca in parcalar:
            px = x0 + int(w0 * harf_sayac / toplam_harf)
            pw = int(w0 * len(parca) / toplam_harf)
            harf_sayac += len(parca)
            if not turkce_kelimeye_benziyor(parca):
                continue
            # İki harfli parçalar ("ge", "yo") gürültüden çok sık çıkar; sadece çok eminse kabul et
            if len(parca) == 2 and guven < _IKI_HARF_MIN_GUVEN:
                continue
            kelimeler.append({
                "ham_ocr": ham,
                "kelime": parca,
                "guven": guven,
                "x": px,
                "y": int(veri["top"][i]) - _KENAR,
                "w": pw,
                "h": int(veri["height"][i]),
            })
    return kelimeler


def kutulari_ciz(goruntu: np.ndarray, kelimeler: list[dict]) -> np.ndarray:
    """Okunan kelimelerin etrafına kutu ve güven skoru çizer (yeşil: emin, turuncu: az emin)."""
    cizimli = goruntu.copy()
    kalinlik = max(2, goruntu.shape[1] // 500)
    yazi_olcek = max(0.6, goruntu.shape[1] / 1600)
    for k in kelimeler:
        x, y, w, h = k["x"], k["y"], k["w"], k["h"]
        renk = (0, 200, 0) if k["guven"] >= 80.0 else (0, 165, 255)
        cv2.rectangle(cizimli, (x, y), (x + w, y + h), renk, kalinlik)
        # OpenCV'nin yazı tipi Türkçe harfleri çizemez; etikete sadece skor yazılır
        cv2.putText(cizimli, f"{k['guven']:.0f}", (x, max(y - 10, 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, yazi_olcek, renk, kalinlik)
    return cizimli