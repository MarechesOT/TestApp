# TestApp Voice Draft Prototype

A minimal, local browser app for testing voice capture, Hebrew/English transcription, editing, and remembered spelling preferences. It uses only Python's standard library; no model, training, or Python package installation is required on the user's computer.

## Run

1. Install Python 3.10 or newer.
2. Open a terminal in this folder and run:

   ```powershell
   python app.py
   ```

3. The app opens at `http://127.0.0.1:8765`. If it does not, open that address manually.
4. Paste a Groq API key in the page, record or upload audio, and click **Transcribe**. The key is held only in the page and sent to Groq for that request; it is not saved to disk.
5. Edit the returned transcript. To teach a spelling, save the recognizer's spelling and the confirmed preferred spelling. A saved preference is applied to exact whole-word matches on future transcripts and supplied as a hint to the recognizer.

Stop the server with `Ctrl+C`. Change the port with `TESTAPP_PORT`, for example:

```powershell
$env:TESTAPP_PORT = "8766"
python app.py
```

## Accuracy and spelling policy

- The prototype calls Groq's multilingual `whisper-large-v3` transcription endpoint and defaults to Hebrew/Aramaic as the primary language. Audio is sent to that provider only when **Transcribe** is clicked.
- The prompt asks for Hebrew and Aramaic in Hebrew letters (not transliteration), and the language selector can switch to auto-detect, Yiddish, or English.
- It does not call an LLM to rewrite or polish the transcript. The provider may still mishear speech; the raw transcript remains available.
- The app only rewrites a spelling when you have explicitly saved that exact heard-to-preferred pair. It does not claim that every possible Hebrew, Aramaic, Yiddish, or English word has been checked against a complete dictionary.
- Learning is automatic in the practical sense that confirmed preferences are retained and used as hints and exact-match corrections on later recordings. No user-side model training is required.

## Data and privacy

Spelling preferences are stored locally in `data/preferences.sqlite3`. Audio and transcripts are not saved by the server. API keys are not stored. Do not commit local databases, keys, or recordings.

This is an isolated prototype and does not modify the existing Ma'areches app.
