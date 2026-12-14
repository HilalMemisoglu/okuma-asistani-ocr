from pathlib import Path
import cv2

from src.okuyucu import kelimeleri_oku, ana_kelimeleri_sec
from src.ocr_reader import kutulari_ciz
from src.syllable_tts import hecelere_ayir, sesli_oku


def kart_isle(
    gorsel_yolu: str | Path,
    cikti_yolu: str | Path | None = "samples/cikti_kutulu.png",
    ses_acik: bool = True,
    min_guven: float = 55.0,
    sadece_ana_kelime: bool = True,
) -> list[dict]:
    """Fotoğraftaki ana kelimeyi okur, heceler ve seslendirir. Okunan kelimeleri liste olarak döndürür."""
    yol = Path(gorsel_yolu)
    orijinal = cv2.imread(str(yol))  # telefonun EXIF yön bilgisi otomatik uygulanır
    if orijinal is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {yol}")

    sonuc = kelimeleri_oku(orijinal, min_guven=min_guven)
    kelimeler = sonuc["kelimeler"]

    if cikti_yolu is not None:
        cv2.imwrite(str(cikti_yolu), kutulari_ciz(sonuc["goruntu"], kelimeler))

    if sadece_ana_kelime:
        kelimeler = ana_kelimeleri_sec(kelimeler)

    if not kelimeler:
        print("Kelime okunamadı. Kartı yakından, düz ve iyi ışıkta tekrar çekmeyi dene.")
        return []

    print(f"(Seçilen aday: {sonuc['aday']})")
    sonuclar: list[dict] = []
    for k in kelimeler:
        heceler = hecelere_ayir(k["kelime"])
        kayit = {
            "ham_ocr": k["ham_ocr"],
            "guven": k["guven"],
            "kelime": k["kelime"],
            "heceler": heceler,
        }
        sonuclar.append(kayit)
        print(
            f"OCR: {kayit['ham_ocr']} (güven: {kayit['guven']:.0f}) -> "
            f"Kelime: {kayit['kelime']} | Heceler: {' - '.join(heceler)}"
        )
        if ses_acik:
            sesli_oku(kelime=k["kelime"], heceler=heceler)

    return sonuclar


if __name__ == "__main__":
    import sys

    ornek_gorsel = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples/kart.jpeg")
    if not ornek_gorsel.exists():
        print(
            "Lütfen 'samples/kart.jpeg' dosyasını ekle veya "
            "'python main.py samples/senin_kartin.jpeg' şeklinde çalıştır."
        )
    else:
        kart_isle(ornek_gorsel)