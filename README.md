<p align="center">
  <img src="header.svg" alt="okuma-asistani-ocr" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Tesseract-OCR%20(Turkish)-3EA6FF?style=flat-square&labelColor=050607" alt="Tesseract">
  <img src="https://img.shields.io/badge/OpenCV-Python-B65CFF?style=flat-square&logo=opencv&labelColor=050607" alt="OpenCV">
  <img src="https://img.shields.io/badge/Flask-web%20app-3EA6FF?style=flat-square&logo=flask&labelColor=050607" alt="Flask">
</p>

**Reads a word card a child photographs with a phone, splits it into syllables and reads it aloud in Turkish while the syllables light up on screen.**

<p align="center">
  <img src="assets/demo.gif" alt="Demo" width="80%">
</p>

## What it does

| Output | Meaning |
| --- | --- |
| **Word** | The main word on the card (e.g. `ELMA`); small titles are ignored |
| **Syllables** | `EL - MA`, shown large on the computer screen |
| **Voice** | Each syllable, then the whole word, in a natural Turkish voice (Microsoft *Emel*) |
| **Highlight** | The syllable being spoken lights up yellow, the full word turns green |

Built for children who are just learning to read. When the app is not confident, it asks to retake the photo instead of reading a wrong word.

## Results

Tested on **242 word cards** cut from the Turkish Ministry of Education (MEB) 1st-grade reading book.

| Test set | ✅ Correct | ⚠️ Wrong word | Not read | Avg. time |
| --- | --- | --- | --- | --- |
| Simulated phone photos *(table, tilt, shadow, blur)* | 76% | 5% | 19% | 2.0 s |
| Clean crops | 74% | 3% | 23% | 2.3 s |

> **Note:** Clean and photographed cards score almost the same, so the image-processing steps handle photo distortions well. Most remaining errors come from Tesseract on the MEB typeface, especially two-letter syllables (*ye*, *ip*) and ü/ş dots.

## How it works

```mermaid
flowchart LR
    A[Phone photo] --> B[Find & straighten card]
    B --> C[Text mask]
    C --> D[Tesseract<br>Turkish]
    D --> E[Score candidates]
    E --> F[Fix ü/ö/ş/ç]
    F --> G[Syllabify]
    G --> H[Voice + screen highlight]
```

- **Card detection:** colour distance from the table plus white-region detection, then perspective correction.
- **Text mask:** text strokes are thin, pictures and shadows are wide; a morphological *closing* estimates the background and the difference is the text.
- **Candidate search:** whole photo and card crops, dark and light text, rotations if needed; each result is scored by confidence, length and text size.
- **No dictionary:** words are filtered with Turkish word-shape rules (needs a vowel, no 4 consonants in a row), so unseen words can still be read.
- **Voice:** every syllable is synthesised separately, silence is trimmed by energy, and the screen highlight is timed to the audio.

## Quick start

Requirements: **Windows**, **Python 3.10+**, [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) with the **Turkish** language selected during installation, and internet for the voice.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open the address printed in the terminal (e.g. `http://192.168.1.101:5000`) on the phone; the screen page opens on the computer automatically. Phone and computer must be on the **same Wi-Fi**.

Single image without the web app:

```bash
python main.py samples/kart.jpeg
```

Tests:

```bash
python test_kartlar.py [folder]     # OCR accuracy (file name = word, e.g. elma_1.jpg)
python test_heceler.py [--dinle]    # syllabification + listening test
```

## Limitations and next steps

- [ ] Two-letter syllables and ü/ş dots in the MEB typeface are often missed. **Next:** fine-tune Tesseract on the MEB *Temel Yazı* typeface.
- [ ] Tested on cropped and simulated photos only. **Next:** a test set of real phone photos.
- [ ] Printed text only, no handwriting. **Next:** compare with deep-learning OCR (EasyOCR, PaddleOCR).
- [ ] The natural voice needs internet; offline it falls back to a system voice. **Next:** pre-download common syllables.

## Credits

- Test cards are from the MEB 1st-grade *İlk Okuma Yazma* book and are **not included** in this repository.
- Syllabification: [syllabreak](https://pypi.org/project/syllabreak/) · Voice: [edge-tts](https://github.com/rany2/edge-tts)

**Hilal Memişoğlu**, Software Engineering student at Istanbul Aydın University

[![GitHub](https://img.shields.io/badge/GitHub-HilalMemisoglu-3EA6FF?style=flat-square&logo=github&labelColor=050607)](https://github.com/HilalMemisoglu)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Hilal%20Memisoglu-B65CFF?style=flat-square&logo=linkedin&labelColor=050607)](https://www.linkedin.com/in/hilal-memisoglu-72142b305)