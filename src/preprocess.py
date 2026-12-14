import cv2
import numpy as np


def _koseleri_sirala(p: np.ndarray) -> np.ndarray:
    """4 köşeyi sol-üst, sağ-üst, sağ-alt, sol-alt sırasına koyar."""
    toplam = p.sum(axis=1)
    fark = np.diff(p, axis=1).ravel()
    return np.float32([
        p[np.argmin(toplam)], p[np.argmin(fark)], p[np.argmax(toplam)], p[np.argmax(fark)]
    ])


def _maskeden_kart(goruntu, maske, olcek, min_alan=0.03, max_alan=0.97):
    """İkili maskedeki en büyük bölgeyi dörtgen kabul edip perspektifini düzeltir."""
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        return None
    kabuk = cv2.convexHull(max(konturlar, key=cv2.contourArea))
    oran = cv2.contourArea(kabuk) / (maske.shape[0] * maske.shape[1])
    if not (min_alan <= oran <= max_alan):
        return None

    yaklasik = cv2.approxPolyDP(kabuk, 0.02 * cv2.arcLength(kabuk, True), True)
    if len(yaklasik) == 4:
        koseler = yaklasik.reshape(4, 2).astype(np.float32)
    else:
        koseler = cv2.boxPoints(cv2.minAreaRect(kabuk)).astype(np.float32)

    koseler = _koseleri_sirala(koseler / olcek)
    su, sa, sga, sla = koseler
    gen = int(max(np.linalg.norm(sa - su), np.linalg.norm(sga - sla)))
    yuk = int(max(np.linalg.norm(sla - su), np.linalg.norm(sga - sa)))
    if gen < 50 or yuk < 50:
        return None
    hedef = np.float32([[0, 0], [gen - 1, 0], [gen - 1, yuk - 1], [0, yuk - 1]])
    kart = cv2.warpPerspective(goruntu, cv2.getPerspectiveTransform(koseler, hedef), (gen, yuk))
    py, px = int(0.01 * yuk), int(0.01 * gen)
    return kart[py : yuk - py, px : gen - px]


def kart_adaylari(goruntu: np.ndarray) -> list[np.ndarray]:
    """Fotoğraftaki kartı bulup düzeltilmiş hâllerini döndürür (renk farkı ve beyazlık ile).

    Kart bulunamazsa boş liste döner; o zaman tüm fotoğraf kullanılır.
    """
    h, w = goruntu.shape[:2]
    olcek = 600 / max(h, w)
    kucuk = cv2.resize(goruntu, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    kucuk = cv2.GaussianBlur(kucuk, (5, 5), 0)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    adaylar = []

    # Zemin rengi fotoğrafın kenar şeridinden alınır; bu renge uzak olan bölge kart sayılır
    lab = cv2.cvtColor(kucuk, cv2.COLOR_BGR2LAB).astype(np.float32)
    s = max(3, int(0.03 * min(lab.shape[:2])))
    kenar = np.concatenate([lab[:s].reshape(-1, 3), lab[-s:].reshape(-1, 3),
                            lab[:, :s].reshape(-1, 3), lab[:, -s:].reshape(-1, 3)])
    uzaklik = np.linalg.norm(lab - np.median(kenar, axis=0), axis=2)
    uzaklik = np.clip(uzaklik * 3, 0, 255).astype(np.uint8)
    _, m1 = cv2.threshold(uzaklik, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m1 = cv2.morphologyEx(m1, cv2.MORPH_OPEN, cekirdek)
    kart = _maskeden_kart(goruntu, m1, olcek)
    if kart is not None:
        adaylar.append(kart)

    # Beyaz kart: düşük doygunluk + yüksek parlaklık
    hsv = cv2.cvtColor(kucuk, cv2.COLOR_BGR2HSV)
    m2 = cv2.inRange(hsv, (0, 0, 150), (180, 35, 255))
    m2 = cv2.morphologyEx(m2, cv2.MORPH_OPEN, cekirdek)
    kart = _maskeden_kart(goruntu, m2, olcek)
    if kart is not None:
        if not adaylar or abs(kart.shape[0] * kart.shape[1] - adaylar[0].shape[0] * adaylar[0].shape[1]) \
                > 0.05 * kart.shape[0] * kart.shape[1]:
            adaylar.append(kart)

    return adaylar


def boyutlandir(goruntu: np.ndarray, uzun_kenar: int = 1400) -> np.ndarray:
    """Görüntünün uzun kenarını sabit boyuta getirir."""
    olcek = uzun_kenar / max(goruntu.shape[:2])
    yontem = cv2.INTER_AREA if olcek < 1 else cv2.INTER_CUBIC
    return cv2.resize(goruntu, None, fx=olcek, fy=olcek, interpolation=yontem)


def yazi_maskesi(
    goruntu: np.ndarray,
    koyu_yazi: bool = True,
    cekirdek_orani: float = 0.06,
    oran_esigi: float = 0.72,
    min_fark: int = 35,
) -> np.ndarray:
    """Yazıyı siyah, geri kalanı beyaz yapan maske üretir.

    Yazı çizgileri ince, resim ve gölgeler geniştir. Closing ile ince çizgiler silinip zemin tahmin edilir;
    görüntü ile zemin arasındaki fark yazıdır. koyu_yazi=False koyu zemindeki açık yazı içindir.
    """
    if goruntu is None or goruntu.size == 0:
        raise ValueError("Geçerli bir görüntü verilmedi.")
    if goruntu.ndim == 2:
        goruntu = cv2.cvtColor(goruntu, cv2.COLOR_GRAY2BGR)

    # Renkli yazı (turuncu, kırmızı, yeşil...) da koyu görünsün diye en küçük kanal
    if koyu_yazi:
        kanal = goruntu.min(axis=2)
    else:
        kanal = 255 - goruntu.max(axis=2)
    kanal = cv2.medianBlur(kanal, 3)

    # Zemin tahmini küçük boyutta yapılır (hızlı), sonra büyütülür
    h, w = kanal.shape
    kucult = 4
    kucuk = cv2.resize(kanal, (w // kucult, h // kucult), interpolation=cv2.INTER_AREA)
    k = max(3, int(cekirdek_orani * max(h, w) / kucult) | 1)
    zemin = cv2.morphologyEx(kucuk, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    zemin = cv2.GaussianBlur(zemin, (5, 5), 0)
    zemin = cv2.resize(zemin, (w, h), interpolation=cv2.INTER_LINEAR)

    kanal_f = kanal.astype(np.float32)
    zemin_f = np.maximum(zemin.astype(np.float32), 1.0)
    yazi = (kanal_f / zemin_f < oran_esigi) & (zemin_f - kanal_f > min_fark)

    maske = np.where(yazi, 0, 255).astype(np.uint8)
    return _gurultu_temizle(maske)


def _gurultu_temizle(maske: np.ndarray) -> np.ndarray:
    """Harf olamayacak bileşenleri (minik noktalar, kenara yapışık şeritler, dev lekeler) siler."""
    h, w = maske.shape
    n, etiket, istat, _ = cv2.connectedComponentsWithStats(255 - maske, connectivity=8)
    if n <= 1:
        return np.full_like(maske, 255)

    # Her bileşen için tut/at kararı tek seferde verilir
    x, y = istat[1:, cv2.CC_STAT_LEFT], istat[1:, cv2.CC_STAT_TOP]
    bw, bh = istat[1:, cv2.CC_STAT_WIDTH], istat[1:, cv2.CC_STAT_HEIGHT]
    alan = istat[1:, cv2.CC_STAT_AREA]
    min_alan = max(6, int(1.5e-5 * h * w))

    kenara_degiyor = (x <= 1) | (y <= 1) | (x + bw >= w - 1) | (y + bh >= h - 1)
    tut = (
        (alan >= min_alan)
        # kenara değen uzun şeritler (masa, kart kenarı) atılır; kenardaki harfler kalır
        & ~(kenara_degiyor & ((bh > 0.25 * h) | (bw > 0.25 * w)))
        & (bh <= 0.5 * h) & (bw <= 0.9 * w)
        # içi boş ince çerçeveler / çizgiler atılır
        & (alan / np.maximum(bw * bh, 1).astype(np.float64) >= 0.06)
    )
    tablo = np.concatenate([[False], tut])  # 0 = arka plan
    return np.where(tablo[etiket], 0, 255).astype(np.uint8)


def yazi_boyunu_ayarla(goruntu: np.ndarray, maske: np.ndarray,
                       hedef_harf_boyu: int = 60, max_kenar: int = 2000) -> tuple[np.ndarray, float]:
    """Harf yüksekliği Tesseract'ın sevdiği aralıkta (~40-100 px) olsun diye ölçek katsayısı bulur."""
    n, _, istat, _ = cv2.connectedComponentsWithStats(255 - maske, connectivity=8)
    boylar = [istat[i, cv2.CC_STAT_HEIGHT] for i in range(1, n) if istat[i, cv2.CC_STAT_HEIGHT] >= 6]
    if not boylar:
        return goruntu, 1.0
    tipik = float(np.percentile(boylar, 90))
    olcek = float(np.clip(hedef_harf_boyu / tipik, 0.35, 3.0))
    # Büyütülmüş görüntü 2000 pikseli geçmesin (gürültülü fotoğrafta Tesseract çok yavaşlar)
    olcek = min(olcek, max(1.0, max_kenar / max(goruntu.shape[:2])))
    if 0.8 < olcek < 1.6:
        return goruntu, 1.0
    yontem = cv2.INTER_AREA if olcek < 1 else cv2.INTER_CUBIC
    return cv2.resize(goruntu, None, fx=olcek, fy=olcek, interpolation=yontem), olcek


def egimi_duzelt(goruntu: np.ndarray, maske: np.ndarray,
                 max_aci: float = 20.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Yazının eğimini projeksiyon profiliyle bulup düzeltir.

    Satırlar yatayken satır başına siyah piksel toplamlarının varyansı en yüksek olur.
    """
    olcek = 400 / max(maske.shape)
    kucuk = cv2.resize(255 - maske, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    if cv2.countNonZero(kucuk) < 50:
        return goruntu, maske, 0.0

    h, w = kucuk.shape
    merkez = (w / 2, h / 2)

    def profil_puani(aci):
        M = cv2.getRotationMatrix2D(merkez, aci, 1.0)
        donuk = cv2.warpAffine(kucuk, M, (w, h))
        return float(np.var(donuk.sum(axis=1, dtype=np.float64)))

    kaba = max(np.arange(-max_aci, max_aci + 0.1, 2.0), key=profil_puani)
    ince = max(np.arange(kaba - 2, kaba + 2.1, 0.5), key=profil_puani)
    if abs(ince) < 1.5:
        return goruntu, maske, 0.0

    H, W = maske.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), float(ince), 1.0)
    duz_maske = cv2.warpAffine(maske, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=255)
    duz_goruntu = cv2.warpAffine(goruntu, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    return duz_goruntu, duz_maske, float(ince)