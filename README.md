# SoundSeek

> A voice-controlled music recommendation system powered by a two-tower neural network and OpenAI Whisper.

---

SoundSeek lets you find music by describing what you want — out loud. Speak a natural language query (e.g., *"something upbeat and electronic"*), and the system records your voice, transcribes it, encodes it into a semantic embedding, and surfaces the top matching tracks, opening them directly via Spotify preview links.

## How It Works

```
Microphone → Whisper → DistilBERT → Cosine Similarity → Spotify Playback
```

1. **Voice capture** — Records 10 seconds of audio from your microphone.
2. **Transcription** — Audio is transcribed locally using [OpenAI Whisper](https://github.com/openai/whisper).
3. **Query encoding** — The transcript is encoded into a 128-dim vector by a fine-tuned DistilBERT model.
4. **Song matching** — Cosine similarity is computed against precomputed embeddings for every song in the dataset.
5. **Playback** — Top 5 matches are opened sequentially via their Spotify preview URLs.

## Architecture

SoundSeek uses a **two-tower (dual encoder)** model trained with **triplet contrastive loss**:

| Tower | Model | Input | Output |
|---|---|---|---|
| Query Tower | DistilBERT + Linear projection | Voice query text | 128-dim embedding |
| Song Tower | MLP (input → 256 → 128) | Numeric song features | 128-dim embedding |

Training data consists of 8,000 synthetic triplets `(query_text, positive_song, negative_song)` auto-generated from song tags — for example, a song tagged `["rock", "energetic"]` produces the training query `"rock energetic"`. The model learns to pull matching query–song pairs together and push non-matching ones apart.

**Loss:**
```
L = max(0, margin − cos_sim(query, pos) + cos_sim(query, neg))
```

## Project Structure

```
SoundSeek/
├── data/
│   ├── raw/                  # Original MusicInfo dataset
│   ├── processed/            # Multi-hot encoded CSVs and training triplets
│   └── user/                 # Recorded audio and transcriptions
├── models/
│   └── v0/                   # Trained model checkpoints
├── modules/
│   ├── query_encoder.py      # DistilBERT-based query encoder
│   └── song_encoder.py       # MLP-based song encoder
├── notebooks/
│   ├── preprocess.ipynb      # Data preprocessing exploration
│   └── two_tower.ipynb       # Model training notebook
├── scripts/
│   ├── final_workflow.py     # End-to-end pipeline entry point
│   ├── inference.py          # Model loading and recommendation logic
│   ├── record_audio.py       # Microphone capture
│   ├── voice_to_text.py      # Whisper transcription
│   ├── build_triplets.py     # Synthetic training triplet generation
│   ├── tags_to_numeric.py    # Multi-hot tag encoding
│   └── load_triplets.py      # Triplet inspection utility
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.10+
- A working microphone
- [ffmpeg](https://ffmpeg.org/) installed and available on your `PATH` (required by Whisper)
- A [Hugging Face](https://huggingface.co/) account and API key

### Installation

```bash
git clone https://github.com/RipunjG/SoundSeek.git
cd SoundSeek

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Environment Setup

Create `miscellaneous/.env`:

```env
HUGGING_FACE_API_KEY=your_api_key_here
```

## Data Pipeline

Run these steps once to prepare training data from the raw dataset:

```bash
# Convert raw tags to multi-hot encoded columns
python scripts/tags_to_numeric.py

# Generate synthetic training triplets
python scripts/build_triplets.py
```

Then open `notebooks/two_tower.ipynb` to train the two-tower model.

## Usage

With trained model weights in `models/v1/`, run the full pipeline:

```bash
python scripts/final_workflow.py
```

The script records audio, transcribes it, finds the top 5 song matches, and opens each Spotify preview URL in your browser. Press **Enter** to advance to the next track.

> [!NOTE]
> Place trained weights at `models/v1/query_encoder_finetuned.pth` and `models/v1/song_encoder.pth` before running inference.

## Training Parameters (v0)

| Parameter | Value |
|---|---|
| Embedding dim | 128 |
| Margin | 1.0 |
| Batch size | 8 |
| Learning rate | 1e-4 |
| Epochs | 3 |

## Tech Stack

| Layer | Technology |
|---|---|
| Speech-to-text | [OpenAI Whisper](https://github.com/openai/whisper) |
| Query encoding | [DistilBERT](https://huggingface.co/distilbert-base-uncased) via Hugging Face Transformers |
| Model training | [PyTorch](https://pytorch.org/) |
| Audio capture | [sounddevice](https://python-sounddevice.readthedocs.io/) + [scipy](https://scipy.org/) |
| Data processing | [pandas](https://pandas.pydata.org/) + [numpy](https://numpy.org/) |
| Playback | Spotify preview URLs via `webbrowser` |

## Author

**Ripunj Gupta** — [GitHub](https://github.com/RipunjG)
