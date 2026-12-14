import re

UNLULER = set("aeıioöuüAEIİOÖUÜ")
_HARF = r"a-zA-ZçğıöşüÇĞİÖŞÜâîûÂÎÛ"


def tr_kucuk(metin: str) -> str:
    """Türkçe kurallarına göre küçük harfe çevirir (I -> ı, İ -> i)."""
    return metin.replace("I", "ı").replace("İ", "i").lower()


def metin_temizle(metin: str) -> str:
    """Türkçe harfler dışındaki gereksiz karakterleri temizler ve fazla boşlukları sadeleştirir."""
    if not metin:
        return ""
    temiz = re.sub(rf"[^{_HARF}\s]", " ", metin)
    return re.sub(r"\s+", " ", temiz).strip()


def turkce_kelimeye_benziyor(kelime: str) -> bool:
    """Sözlük kullanmadan kelimenin Türkçe olabilecek yapıda olup olmadığına bakar.

    Masa dokusu ve resim kenarlarından çıkan 'YT', 'kKrR' gibi parçaları eler.
    """
    if len(kelime) < 2 or not re.fullmatch(rf"[{_HARF}]+", kelime):
        return False

    # En az bir ünlü olmalı, ünlü oranı çok düşük olmamalı
    unlu_sayisi = sum(ch in UNLULER for ch in kelime)
    if unlu_sayisi == 0 or unlu_sayisi / len(kelime) < 0.2:
        return False

    # Türkçede 3'ten fazla ünsüz yan yana gelmez; aynı harf 3 kez tekrarlanmaz
    if re.search(rf"[^{''.join(UNLULER)}]{{4,}}", kelime):
        return False
    if re.search(r"(.)\1\1", kelime):
        return False

    # Büyük/küçük harf karışıklığı: sadece "ELMA", "elma", "Elma" kabul
    govde = kelime[1:]
    if not (kelime.isupper() or kelime.islower() or (kelime[0].isupper() and govde.islower())):
        return False

    return True