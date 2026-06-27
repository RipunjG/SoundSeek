## Installation

Before running the project, ensure you have installed all required dependencies:

```bash
pip install -r requirements.txt
```

---

## Steps to Run

### 1. Record Your Audio

```bash
python record_audio.py
```

- Speak into the microphone for **10 seconds**.
- The recording will be saved as `output.wav`.

---

### 2. Transcribe Into Text

```bash
python voice_to_text.py
```

- The transcription will be saved as `transcription.txt`.

---

### 3. Extract Tags

```bash
python tags_extraction.py
```

- Extracted tags will be saved in `extracted_tags.txt`.

---

### 4. Get Top Recommendations

Run the full inference pipeline:

```bash
python scripts/final_workflow.py
```

This opens the top 5 Spotify preview links matching your voice query.
