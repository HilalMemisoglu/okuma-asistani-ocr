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

Built for children who are just learning to read. When nothing can be read, it asks to retake the photo.

## Results

| Test set | ✅ Correct | ⚠️ Wrong word | Not read | Avg. time |
| --- | --- | --- | --- | --- |
| Simulated phone photos: 123 MEB cards never used for tuning | 91% | 2% | 7% | 1.0 s |
| Real phone photos from the internet (printed text, 27 crops) | 52% | 19% | 30% | 1.8 s |

Real photos are much harder than simulated ones. Thin book text is read well (*Sena, Atatürk, Nüket, Ülkü*); thick raised letters and coloured frames around syllables are the main failures. The real set is small, so treat that number as a rough estimate.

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
- **Candidate search:** whole photo and card crops, rotations if needed; each result is scored by confidence, length and text size. If nothing is read, the largest text block is cut out and re-read as a single word.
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

## Limitations

- Thick raised letters and coloured syllable frames are not read in real photos.
- About 1 in 5 real photos is read as a wrong word.
- Printed text only; handwriting and outline letters are not read.
- The natural voice needs internet; offline it falls back to a system voice.
- Windows only (sound uses `winsound`) and runs on Flask's development server: fine for a demo, not for production.

## Credits

- Test cards are from the MEB 1st-grade *İlk Okuma Yazma* book; real-photo tests use images found online. Neither is **included** in this repository.
- Syllabification: [syllabreak](https://pypi.org/project/syllabreak/) · Voice: [edge-tts](https://github.com/rany2/edge-tts)

**Hilal Memişoğlu**, Software Engineering student at Istanbul Aydın University

[![GitHub](https://img.shields.io/badge/GitHub-HilalMemisoglu-3EA6FF?style=flat-square&logo=github&labelColor=050607)](https://github.com/HilalMemisoglu)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Hilal%20Memisoglu-B65CFF?style=flat-square&logo=linkedin&labelColor=050607)](https://www.linkedin.com/in/hilal-memisoglu-72142b305)