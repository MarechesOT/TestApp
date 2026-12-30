# Ma'areches Kovetz Ha'aros — מערכת קובץ הערות

A lightweight, runnable Python desktop app for Torah editorial desks (Kovetz Ha'aros, Yeshiva, and Chabad Chassidus editing), specifically tuned for **64-bit Windows PCs with 8 GB RAM and Intel Iris Xe integrated graphics (128 MB dedicated VRAM, 3.8 GB shared memory)**.

---

## Hardware Profile & Voice Typing

Because this machine has **8 GB RAM** and **Intel Iris Xe with only 128 MB dedicated VRAM (3.8 GB shared memory)** — with no dedicated NVIDIA GPU:

- **Default Voice (Groq Whisper Large v3)**: Uses Hebrew as the primary language and asks for Hebrew/Aramaic/Yiddish in Hebrew script, while retaining spoken English in Latin letters. Large v3 is selected over Turbo to prioritize transcription quality.
- **Gemini backup**: If both Groq and Gemini keys are configured, Gemini is tried automatically when Groq fails for chat, review, or voice.
- **Local spelling memory**: Confirmed exact corrections are stored in SQLite on this PC and can be applied deterministically to later transcripts. No generative rewrite runs by default.
- **Approved training samples**: Audio and the transcript you approve are saved locally only when you choose the explicit insert/learn action. Raw ASR output is not treated as corrected ground truth.
- **Important limit**: spelling memory and saved clips improve later recognition hints and enable optional fine-tuning; they do not automatically retrain Whisper on the PC.
- **No CUDA required**: `requirements.txt` contains **zero CUDA dependencies**.
- **Optional Offline Fallback**:
  - **Voice**: `faster-whisper` runs strictly **CPU-only** (`device="cpu"`, `compute_type="int8"`, defaulting to `base` ~145 MB or optional `small` ~460 MB). Includes a **Free RAM** button to unload the model when done.
  - **AI Chat / Review**: Optional local **Ollama** endpoint (`qwen2.5:1.5b` or `qwen2.5:3b` recommended for 8 GB RAM).
- **Acoustic Fine-Tuning**: Use the one-click **Export Training Dataset (JSONL/ZIP)** button in the Voice tab and run Whisper LoRA fine-tuning on **Google Colab's free T4 GPU** (instructions below).

---

## Features Included

1. **RTL Rich Text Editor (`editor.py`)**
   - Native right-to-left (`dir="rtl"`) Hebrew/Aramaic/Yiddish/English editing.
   - Bold, Italic, Underline, Headings (H1–H3), lists, alignment, RTL/LTR toggle, and numbered `הערה` (footnote) insertion.
   - **Save Edits** stores rich formatting in the local Ha'aros database; `.docx` export remains available.
   - Save/load `.html`, `.txt`, `.md`, and optional `.docx` (if `python-docx` is installed).

2. **Ashkenazi Voice Recognition & Correction Memory (`voice_engine.py`)**
   - Records microphone audio to 16 kHz mono `.wav` (`sounddevice` + `soundfile`).
   - Transcribes via **Groq Whisper Large v3** by default, with Gemini and CPU-only `faster-whisper` as alternatives.
   - Saves user-confirmed word/phrase correction rules in `data/learning.db`; exact saved forms can be applied deterministically.
   - An optional AI proofreader is off by default because it can rewrite the transcript.
   - Saves `(audio_clip, approved_transcript)` locally only after the user chooses the learning/insert action; these samples can be exported for optional Colab fine-tuning.

3. **PDF-to-EPUB 3 Bank with Multi-Folder Sync (`pdf_epub_bank.py`)**
   - Manage a persisted list of **multiple source PDF folders** (Add Folder, Remove, toggle **Recursive** subfolder scan).
   - **Scan & Sync Folders** runs in a background thread (`QThread`) with progress bar and converted/skipped/errors summary. Uses path + modified time + fast hash so repeat scans skip unchanged PDFs instantly.
   - Converts digital PDFs to clean **RTL Hebrew EPUB 3** preserving **bold** (`flags & 16` / bold font names -> `<strong>`) and heuristically separating **ha'aros (footnotes)** into `<aside epub:type="footnote">`.
   - Indexes extracted text & footnotes into a local **SQLite FTS5** database (`data/source_bank.db`) for instant low-RAM search.
   - Add and index multiple UTF-8/Windows-Hebrew `.txt` sources directly from the Indexed Books tab.
   - Optional **Tesseract OCR (`heb`)** hook for scanned PDFs with clear feedback if Tesseract is not installed.

4. **Torah Sources Sidebar (`sources_sidebar.py`)**
   - Scans your document or highlighted selection for English & Hebrew references (e.g., *Berachos 2a*, *Tanya 1*, *רמב"ם*, *תניא*, *לקוטי שיחות*).
   - Queries **Sefaria's free public API** AND your **local FTS5 EPUB bank** simultaneously.
   - One-click **Paste into Editor** or **Insert as Ha'ara**.
   - Hebrew/English keyboard-layout alternatives are used only when they resolve to a known alias or full source title.

5. **Style-Matching AI Chat (`chat_panel.py`)**
   - Automatically includes an excerpt of your active document + your custom style profile notes so drafts match your exact Kovetz Ha'aros / Chabad tone.
   - One-click **Insert Last Reply** at cursor.

6. **Suggest-Only Document Reviewer (`reviewer.py`)**
   - Requests structured JSON suggestions (`original`, `suggested`, `reason`, `category`).
   - Explicitly checks clear spelling mistakes while protecting saved custom spellings and Roshei Teivos.
   - **Never modifies your document automatically.**
   - **Accept** / **Reject** / **Accept All** cards.

7. **Version History & Notes (`history_panel.py`)**
   - Persists document snapshots in `data/history.db` with timestamp, document label, and short user note.
   - Automatically saves a safety snapshot before applying **Accept** or **Accept All** review edits.
   - Preview old text, view a unified diff vs the current editor, edit snapshot notes, and **restore any version with one click** (automatically backing up the current text first).

8. **Custom vocabulary and legacy import**
   - Manage custom spelling corrections and learned Torah terms in **Tools → Manage Custom Spellings & Learned Words**; manage Roshei Teivos in **Tools → Manage Roshei Teivos**.
   - **File → Import Old App Data** imports local settings, databases, recordings, documents, and library assets. Databases are integrity-checked and the current data/library are moved to a dated local backup before importing.

---

## Step 1: Install 64-bit Python 3.11+ on Windows

1. Download **Python 3.11 or 3.12 (Windows installer, 64-bit)** from [python.org/downloads/windows/](https://www.python.org/downloads/windows/).
2. On the first installer screen, **check the box: "Add python.exe to PATH"**.
3. Finish the installation.

---

## Step 2: Configure Voice Transcription

1. Create a Groq API key at [console.groq.com/keys](https://console.groq.com/keys).
2. Open **Settings -> Preferences & API Keys… -> AI & API Keys**, paste the key, and click **Save**. It stays in the local `data/config.json`.
3. Optionally add a Gemini key on the same settings page to enable the automatic backup for chat, review, and voice.
4. Keep `data/` private and backed up locally. It contains the database, settings, and potentially voice samples. GitHub stores source code only; the database and user content are ignored by Git.

Run the focused voice-default/request tests from the project folder with:

```bat
python -m unittest test_voice_defaults.py
```

---

## Step 3: Run the App Directly (`run_app.bat`)

1. Unzip this folder somewhere permanent (e.g. `C:\Apps\MaarechesKovetzHaaros\`).
2. Double-click **`run_app.bat`**.
   - On the first run, it automatically creates `.venv` and installs all required packages from `requirements.txt` (no CUDA needed).
   - On every run after that, it launches the desktop app immediately.
3. If dependencies are already installed in your active Python environment, you can also run `python app.py` from this folder.

---

## Step 4: Compile a Standalone 64-bit Windows `.exe` (`build_exe.bat`)

> Note: This starter package contains the complete source code and build script — **the `.exe` itself is not pre-compiled**. Because PyInstaller builds native binaries for the OS it runs on, run `build_exe.bat` once on your Windows PC.

1. Double-click **`build_exe.bat`**.
2. PyInstaller builds a fast-starting `--onedir` bundle (recommended over `--onefile` for PySide6 + PyMuPDF startup speed and reliability).
3. When it finishes, launch:
   ```text
   dist\MaarechesKovetzHaaros\MaarechesKovetzHaaros.exe
   ```

---

## Optional Extras (Uncomment in `requirements.txt`)

- **Offline CPU-only Whisper**:
  ```bat
  .venv\Scripts\pip install faster-whisper
  ```
  Runs strictly with `device="cpu"` and `compute_type="int8"` (no NVIDIA GPU / CUDA required).
- **Word (`.docx`) Support**:
  ```bat
  .venv\Scripts\pip install python-docx
  ```
- **Scanned PDF OCR (`heb`)**:
  Install Tesseract OCR for Windows (include Hebrew `heb` language data during setup), then run:
  ```bat
  .venv\Scripts\pip install pytesseract pillow
  ```
  *Note: OCR on scanned PDFs cannot reliably detect bold fonts or dense marginalia/footnotes compared to digital PDFs.*

---

## Optional: Fine-Tune Ashkenazi Whisper on Google Colab (Free T4 GPU)

Your 8 GB RAM / Intel Iris Xe PC cannot train Whisper locally, so the app collects clean training data for you:

1. In the **Voice** tab, record, edit the transcript, then explicitly choose **Use Edited Transcript & Save Learning Sample**.
2. The app remembers spelling corrections immediately; acoustic model fine-tuning is not automatic. Once you have collected suitable clips, click **Export Training Dataset (JSONL/ZIP)**.
3. Upload the exported `.zip` from `data/exports/` to **Google Colab** with Runtime -> **T4 GPU** (free tier).
4. Load `metadata.jsonl` and the referenced files under `clips/` or `audio/` with Hugging Face `datasets` and run a lightweight LoRA fine-tune (`peft`) on `openai/whisper-small` or `openai/whisper-medium` with Hebrew/mixed tokenizer settings, then export the merged model to CTranslate2 (`ct2-transformers-converter`) with `int8` quantization to drop back into your offline `faster-whisper` folder.

---


---

## Cloud PDF OCR (Run While Your PC Is Closed)

Desktop apps pause when Windows sleeps or powers off. For large scanned seforim, use the included **`colab_pdf_ocr.ipynb`** notebook:

1. Open [Google Colab](https://colab.research.google.com/) and upload `colab_pdf_ocr.ipynb`.
2. Put your PDFs in Google Drive under `Kovetz_PDF_Input`.
3. Run the cells and paste your free Gemini API key when prompted.
4. Every finished page is cached as JSON in `Kovetz_OCR_Cache` (safe against disconnects/resume).
5. Finished RTL Hebrew EPUB 3 files (bold + ha'aros) are written to `Kovetz_EPUB_Output` — copy or sync them into `library/epubs/`.

## Inline Ha'aros, Microsoft Word Export & Free Online Database (v14)

### 1. Inline Ha'aros & One-Click Word Workflow
- Insert Ha'aros / Marei Mekomos with **`＋ הערה`** (or directly from the Sources sidebar) as readable inline markers:
  `[[הערה: רמב"ם הל' שבת א:א | תוכן ההערה]]`
- Click **`📋 Copy for Word`** to copy rich RTL HTML + plain text to the clipboard so pasting straight into Microsoft Word (`Ctrl+V`) preserves RTL direction, bold title, superscript numbers, and a numbered **הערות ומראי מקומות** section at the bottom with a separator rule.
- Click **`📄 Export Word (.docx)`** to save a valid RTL Hebrew `.docx` file with **real Word bottom-of-page Footnotes XML (`word/footnotes.xml`)** — works natively even without extra packages!

### 2. Free Online Database Setup (Google Sheets — 3 Steps)
Your Ha'aros are always saved locally in SQLite (`data/history.db` → `haaros_records` with **Name, Title, Body, Ha'aros, Tags, Updated At**) and work 100% offline. To sync them to a free Google Sheet:

1. Create a new blank **Google Sheet** in your Google Drive.
2. Open **Extensions → Apps Script**, clear the starter code, paste the contents of **`google_sheets_sync.gs`**, and click **Deploy → New deployment → Web app** (*Execute as: Me*, *Who has access: Anyone*).
3. Copy the Web App URL (ending in `/exec`), paste it into **Settings → OCR & Editor → Online DB URL (Sheets)**, and save. Your saves will auto-push, and **`☁ Sync Online DB`** in the **Ha'aros Database** drawer performs a two-way merge.

## Project File Structure

```text
maareches_kovetz_haaros/
├── main.py              # Main QMainWindow & menu/tab wiring
├── editor.py            # RTL editor, DB fields (Name/Title/Tags), Word copy/export
├── word_export.py       # Inline Ha'aros parser, RTL .docx footnotes XML & Word clipboard
├── cloud_sync.py        # Google Sheets Apps Script sync & Torah source/AI auto-tagging
├── google_sheets_sync.gs # Ready-to-paste Google Apps Script Web App for free online DB
├── voice_engine.py      # Mic recording, Gemini/CPU Whisper, learning loop & ZIP export
├── pdf_epub_bank.py     # PDF->RTL EPUB 3 (bold + ha'aros), multi-folder sync, FTS5
├── sources_sidebar.py   # Hebrew/English ref scanner, Sefaria API + local FTS5 search
├── chat_panel.py        # Style-matching AI chat panel
├── reviewer.py          # Suggest-only AI reviewer with Accept/Reject & auto-backup
├── history_panel.py     # Version history browser, notes, diff & one-click restore
├── settings_dialog.py   # API keys, AI/Voice backend toggle, OCR path & style notes
├── ai_client.py         # Unified Gemini free-tier + Ollama offline client
├── db.py                # SQLite stores (learning.db, source_bank.db, history.db)
├── requirements.txt     # Lightweight dependencies (ZERO CUDA required)
├── run_app.bat          # Windows venv setup & launcher
├── build_exe.bat        # Windows PyInstaller --onedir .exe builder
└── README.md            # This guide
```


## How Fine-Tuning Works (Step-by-Step)

1. **Collect your voice clips** — Record directly in the app (**Train My Voice → Read Cards**), import phone recordings (**Import Full Recording**), or import Phrase Trainer / merged ZIPs (**Load Training Set (ZIP)**). All imported clips are saved into `data/training_dataset/audio/` and tracked in `data/learning.db`.
2. **Export & upload dataset** — Click **Export Training Dataset ZIP**, name it `ashkenazi_voice_training_dataset.zip`, and upload it to the **root of My Drive**.
3. **Train on Google Colab (free T4 GPU)** — Open `colab_whisper_finetune (correct version).ipynb` in Google Colab, set **Runtime → Change runtime type → T4 GPU**, and run all cells.
4. **Load your fine-tuned model in the app** — Download and unzip the exported CTranslate2 model folder (must contain `model.bin` and `config.json`) into `data/whisper_finetuned/`, then click **Browse…** next to **Custom Fine-Tuned Model Folder** in **Settings → Voice & Whisper** (click **Clear / Use Default** anytime to switch back).
5. **Keep your `data/` folder when upgrading** — Always preserve your `data/` folder when updating to newer app versions so recordings, imported training sets, learned words, and saved ha'aros stay intact.
