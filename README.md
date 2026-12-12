# RAG-Based Video Assistant

A local retrieval-augmented generation (RAG) project that turns tutorial videos into searchable transcripts and answers questions with relevant video titles and timestamps.

The included data covers an HTML tutorial series. The pipeline:

1. Converts source videos to MP3 audio.
2. Transcribes and translates the audio into timestamped JSON chunks.
3. Creates vector embeddings for all transcript chunks.
4. Retrieves the most relevant chunks for a user question.
5. Sends the retrieved context to a local LLM for a time-specific answer.

## Project structure

```text
RAG Based AI/
|-- Videos/               # Source tutorial videos
|-- audios/               # Extracted MP3 files
|-- jsons/                # Whisper transcripts with timestamps
|-- embeddings.joblib     # Prebuilt pandas DataFrame with embeddings
|-- video_to_mp3.py       # Extracts MP3 audio from videos
|-- mp3_to_jsons.py       # Transcribes audio and translates it to JSON
|-- read_chunks.py        # Builds embeddings for all JSON transcript chunks
|-- preprocess_chunks.py  # Development/test version of embedding generation
|-- process_incoming.py   # CLI question-answering script
|-- prompt.txt            # Example generated prompt and retrieved context
```

## Prerequisites

- Python 3.10 or newer
- FFmpeg available on `PATH`
- [Ollama](https://ollama.com/) running on `http://localhost:11434`
- NVIDIA GPU and compatible PyTorch/CUDA setup recommended for Whisper's `large-v2` model

Install the Python dependencies:

```bash
pip install openai-whisper pandas numpy scikit-learn requests joblib
```

Pull the Ollama models used by the project:

```bash
ollama pull bge-m3
ollama pull llama3.2
```

Make sure Ollama is running before generating embeddings or querying the assistant.

## Setup and usage

Run all commands from the project root.

### 1. Extract audio from videos

```bash
python video_to_mp3.py
```

The script uses FFmpeg and writes MP3 files into the `audios/` directory. Before running it, check that `video_to_mp3.py` points to the actual `Videos/` folder in your environment.

### 2. Create transcripts

```bash
python mp3_to_jsons.py
```

This script:

- Loads the Whisper `large-v2` model.
- Reads MP3 files from `audios/`.
- Translates speech to English.
- Writes timestamped chunks to `jsons/`.
- Skips a JSON file if that file already exists.

Transcript JSON files use this structure:

```json
{
    "chunks": [
        {
            "number": "4",
            "title": "Heading, Paragraphs and Links",
            "start": 147.92,
            "end": 149.6,
            "text": "Translated transcript text"
        }
    ],
    "text": "Full translated transcript"
}
```

### 3. Build the embedding index

```bash
python read_chunks.py
```

The script sends transcript chunks to the Ollama `bge-m3` embedding endpoint and saves the resulting pandas DataFrame to `embeddings.joblib`.

`preprocess_chunks.py` is a smaller test/development variant that intentionally limits processing to a few chunks.

### 4. Ask a question

```bash
python process_incoming.py
```

Enter a question when prompted, for example:

```text
Enter your query: where is CSS taught?
```

The assistant:

1. Embeds the question with `bge-m3`.
2. Compares it with the stored chunk embeddings.
3. Selects the three nearest chunks.
4. Sends those chunks and the question to Ollama's `llama3.2` model.
5. Prints an answer containing the relevant video title and timestamp range.

The final prompt is also written to `prompt.txt`.

## Regenerating the index

After adding or changing files in `jsons/`, regenerate the data used by the assistant:

```bash
python read_chunks.py
python process_incoming.py
```

## Notes

- The scripts expect to run from the repository root because they use relative paths such as `audios/`, `jsons/`, and `embeddings.joblib`.
- Ollama must be reachable at `http://localhost:11434`.
- Whisper uses the `hi` source language and requests translation to English.
- The current retrieval implementation is cosine similarity over the chunk embeddings.
- The project is designed for a local tutorial-series knowledge base; unrelated questions may receive a restriction response because the prompt tells the model to answer only from the available video context.
