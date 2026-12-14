"""Okuma Asistanı web uygulaması: telefondan gelen fotoğrafı okur, ekranda heceler ve seslendirir.

Çalıştırma: python app.py  (ayrıntılar README'de)
"""
import base64
import logging
import queue
import socket
import threading
import time
import webbrowser

import cv2
import numpy as np
from flask import Flask, jsonify, request

from src.okuyucu import kelimeleri_oku, ana_kelimeleri_sec
from src.ocr_reader import kutulari_ciz
from src.syllable_tts import hecelere_ayir, sesli_oku

PORT = 5000
app = Flask(__name__)


class _DurumSatiriniGizle(logging.Filter):
    """Ekranın saniyede birkaç kez yaptığı GET /durum isteklerini terminale yazma."""

    def filter(self, kayit: logging.LogRecord) -> bool:
        return "/durum" not in kayit.getMessage()


logging.getLogger("werkzeug").addFilter(_DurumSatiriniGizle())

# Ekran sayfasının okuduğu ortak durum (iki thread kullandığı için kilitle korunur)
_kilit = threading.Lock()
_durum = {
    "surum": 0,            # her yeni fotoğrafta artar; ekran yeni sonucu böyle anlar
    "kelimeler": [],       # [{"kelime": "ELMA", "heceler": ["EL", "MA"]}, ...]
    "aktif_kelime": None,  # şu an okunan kelimenin sırası
    "aktif_hece": None,    # şu an okunan hece; -1 = tam kelime; None = okuma yok
    "foto": "",            # kutulu fotoğraf (base64 jpg)
    "mesaj": "Telefondan bir fotoğraf gönder.",
    "sure": 0.0,
}


def _guncelle(**alanlar):
    with _kilit:
        _durum.update(alanlar)


# Seslendirme: okumalar kuyruğa girer, ayrı bir thread sırayla okur
_ses_kuyrugu: queue.Queue = queue.Queue()


def _ses_iscisi():
    """Kuyruktaki okumaları sırayla seslendirir; yeni fotoğraf gelirse eskisini bırakır."""
    try:  # Windows'ta ses motoru bu thread'de COM başlatılmasını ister
        import comtypes
        comtypes.CoInitialize()
    except Exception:
        pass

    while True:
        surum, kelimeler = _ses_kuyrugu.get()
        for i, k in enumerate(kelimeler):
            with _kilit:
                if _durum["surum"] != surum:
                    break  # bu arada yeni fotoğraf geldi; eskisini okumayı bırak
            _guncelle(aktif_kelime=i, aktif_hece=0)
            try:
                sesli_oku(
                    kelime=k["kelime"],
                    heceler=k["heceler"],
                    adim=lambda h, i=i: _guncelle(aktif_kelime=i, aktif_hece=h),
                )
            except Exception as hata:
                print("Seslendirme hatası:", hata)
            time.sleep(0.4)
        with _kilit:
            if _durum["surum"] == surum:
                _durum["aktif_kelime"] = None
                _durum["aktif_hece"] = None


def _oku_kuyruga_ekle():
    with _kilit:
        surum, kelimeler = _durum["surum"], list(_durum["kelimeler"])
    while not _ses_kuyrugu.empty():  # bekleyen eski okumaları at
        try:
            _ses_kuyrugu.get_nowait()
        except queue.Empty:
            break
    if kelimeler:
        _ses_kuyrugu.put((surum, kelimeler))


# API 
@app.post("/yukle")
def yukle():
    dosya = request.files.get("foto")
    if dosya is None:
        return jsonify(hata="Fotoğraf gelmedi."), 400

    veri = np.frombuffer(dosya.read(), np.uint8)
    goruntu = cv2.imdecode(veri, cv2.IMREAD_COLOR)  # telefonun yön (EXIF) bilgisi uygulanır
    if goruntu is None:
        return jsonify(hata="Fotoğraf açılamadı. JPEG/PNG olarak tekrar dene."), 400

    _guncelle(mesaj="Okunuyor...", aktif_kelime=None, aktif_hece=None)
    t = time.time()
    sonuc = kelimeleri_oku(goruntu)
    ana = ana_kelimeleri_sec(sonuc["kelimeler"])
    kelimeler = [{"kelime": k["kelime"], "heceler": hecelere_ayir(k["kelime"])} for k in ana]
    sure = time.time() - t

    cizimli = kutulari_ciz(sonuc["goruntu"], sonuc["kelimeler"])
    olcek = 700 / max(cizimli.shape[:2])
    cizimli = cv2.resize(cizimli, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
    _, jpg = cv2.imencode(".jpg", cizimli, [cv2.IMWRITE_JPEG_QUALITY, 80])

    with _kilit:
        _durum["surum"] += 1
        _durum.update(
            kelimeler=kelimeler,
            foto=base64.b64encode(jpg.tobytes()).decode("ascii"),
            mesaj="" if kelimeler else "Kelime okunamadı. Kartı yakından, düz ve iyi ışıkta tekrar çek.",
            sure=round(sure, 1),
        )
    _oku_kuyruga_ekle()
    print(f"Okunan: {[k['kelime'] for k in kelimeler]}  ({sure:.1f} sn, {sonuc['aday']})")
    return jsonify(kelimeler=kelimeler, sure=round(sure, 1))


@app.get("/durum")
def durum():
    with _kilit:
        return jsonify(_durum)


@app.post("/tekrar")
def tekrar():
    _oku_kuyruga_ekle()
    return jsonify(ok=True)


# Sayfalar 
TELEFON_SAYFASI = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Okuma Asistanı</title>
<style>
  body{margin:0;font-family:system-ui,sans-serif;background:#fff8ec;color:#1d2b4f;
       display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100vh;text-align:center}
  h1{font-size:1.6rem;margin:0 0 24px}
  label{display:block;background:#ff7a45;color:#fff;font-size:1.6rem;font-weight:700;
        padding:28px 36px;border-radius:24px;box-shadow:0 6px 0 #c94f22;cursor:pointer;user-select:none}
  label:active{transform:translateY(4px);box-shadow:0 2px 0 #c94f22}
  input{display:none}
  #bilgi{margin-top:28px;font-size:1.3rem;min-height:3em;padding:0 16px}
  .kelime{font-size:2.4rem;font-weight:800;letter-spacing:2px}
</style></head><body>
  <h1>Okuma Asistanı</h1>
  <label>📷 Fotoğraf çek<input id="foto" type="file" accept="image/*" capture="environment"></label>
  <div id="bilgi">Kelimeyi çek, bilgisayar sesli okusun.</div>
<script>
const bilgi = document.getElementById('bilgi');
document.getElementById('foto').addEventListener('change', async (e) => {
  const dosya = e.target.files[0];
  if (!dosya) return;
  bilgi.textContent = 'Gönderiliyor ve okunuyor...';
  const form = new FormData(); form.append('foto', dosya);
  try {
    const cevap = await fetch('/yukle', {method: 'POST', body: form});
    const veri = await cevap.json();
    if (veri.hata) { bilgi.textContent = veri.hata; }
    else if (!veri.kelimeler.length) { bilgi.textContent = 'Kelime bulunamadı, tekrar dene.'; }
    else {
      bilgi.innerHTML = veri.kelimeler.map(k => `<div class="kelime">${k.heceler.join(' - ')}</div>`).join('')
        + `<div style="font-size:1rem;margin-top:8px">${veri.sure} sn</div>`;
    }
  } catch (err) { bilgi.textContent = 'Bağlantı hatası: bilgisayar ile aynı Wi-Fi ağında mısın?'; }
  e.target.value = '';
});
</script></body></html>"""

EKRAN_SAYFASI = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<title>Okuma Asistanı - Ekran</title>
<style>
  body{margin:0;font-family:system-ui,sans-serif;background:#fff8ec;color:#1d2b4f;height:100vh;
       display:grid;grid-template-columns:1fr 360px}
  main{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:28px;padding:24px}
  .satir{display:flex;gap:18px;flex-wrap:wrap;justify-content:center}
  .hece{font-size:7rem;font-weight:800;padding:8px 30px;border-radius:28px;background:#fff;
        border:6px solid #e6dcc8;transition:all .15s;letter-spacing:4px}
  .hece.aktif{background:#ffd84d;border-color:#ff9f1c;transform:scale(1.12)}
  .tam{font-size:4rem;font-weight:800;color:#9aa3b8;letter-spacing:6px;transition:all .15s}
  .tam.aktif{color:#1d7a46;transform:scale(1.15)}
  .grup{display:flex;flex-direction:column;align-items:center;gap:14px;opacity:.35;transition:opacity .2s}
  .grup.simdi, .grup.bos{opacity:1}
  #mesaj{font-size:2rem;color:#6b7590;text-align:center}
  aside{background:#1d2b4f;color:#fff;padding:20px;display:flex;flex-direction:column;gap:14px}
  aside img{width:100%;border-radius:12px;background:#000}
  button{font-size:1.4rem;padding:14px;border:0;border-radius:14px;background:#ff7a45;color:#fff;font-weight:700;cursor:pointer}
  .kucuk{font-size:.95rem;color:#c9d0e0;line-height:1.5}
</style></head><body>
<main id="sahne"><div id="mesaj">Telefondan bir fotoğraf gönder.</div></main>
<aside>
  <button onclick="fetch('/tekrar',{method:'POST'})">🔊 Tekrar oku</button>
  <img id="foto" alt="">
  <div class="kucuk" id="alt"></div>
  <div class="kucuk">Telefon adresi:<br><b>__TELEFON_ADRESI__</b></div>
</aside>
<script>
let sonSurum = -1;
const sahne = document.getElementById('sahne');

function ciz(d) {
  if (!d.kelimeler.length) {
    sahne.innerHTML = `<div id="mesaj">${d.mesaj || 'Telefondan bir fotoğraf gönder.'}</div>`;
    return;
  }
  sahne.innerHTML = d.kelimeler.map((k, i) => `
    <div class="grup bos" data-i="${i}">
      <div class="satir">${k.heceler.map((h, j) => `<span class="hece" data-j="${j}">${h}</span>`).join('')}</div>
      <div class="tam">${k.kelime}</div>
    </div>`).join('');
}

function vurgula(d) {
  document.querySelectorAll('.grup').forEach(g => {
    const i = +g.dataset.i;
    const okuyor = d.aktif_kelime !== null;
    g.classList.toggle('bos', !okuyor);
    g.classList.toggle('simdi', okuyor && i === d.aktif_kelime);
    g.querySelectorAll('.hece').forEach(h =>
      h.classList.toggle('aktif', i === d.aktif_kelime && +h.dataset.j === d.aktif_hece));
    g.querySelector('.tam').classList.toggle('aktif', i === d.aktif_kelime && d.aktif_hece === -1);
  });
}

async function yokla() {
  try {
    const d = await (await fetch('/durum')).json();
    if (d.surum !== sonSurum || (!d.kelimeler.length)) {
      if (d.surum !== sonSurum) {
        sonSurum = d.surum;
        if (d.foto) document.getElementById('foto').src = 'data:image/jpeg;base64,' + d.foto;
        document.getElementById('alt').textContent = d.foto ? `Okuma süresi: ${d.sure} sn` : '';
      }
      ciz(d);
    }
    vurgula(d);
  } catch (e) {}
  setTimeout(yokla, 150);
}
yokla();
</script></body></html>"""


def _yerel_ip() -> str:
    """Bilgisayarın Wi-Fi ağındaki IP adresini bulur (internete veri göndermez)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


TELEFON_ADRESI = f"http://{_yerel_ip()}:{PORT}"


@app.get("/")
def telefon():
    return TELEFON_SAYFASI


@app.get("/ekran")
def ekran():
    return EKRAN_SAYFASI.replace("__TELEFON_ADRESI__", TELEFON_ADRESI)


if __name__ == "__main__":
    threading.Thread(target=_ses_iscisi, daemon=True).start()
    print("=" * 60)
    print(f"  Telefonda aç:   {TELEFON_ADRESI}")
    print(f"  Bilgisayar:     http://localhost:{PORT}/ekran")
    print("  (Telefon ve bilgisayar aynı Wi-Fi ağında olmalı)")
    print("=" * 60)
    threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{PORT}/ekran")).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True, use_reloader=False)