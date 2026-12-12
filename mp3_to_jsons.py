import json
import os
import whisper

model = whisper.load_model("large-v2")

audios = os.listdir("audios")



for audio in audios:
    if "_" in audio:
        number = audio.split("_")[0]
        title = audio.split("_")[1].split(".")[0].strip()

        output_path = f"jsons/{number}_{title}.json"

        if os.path.exists(output_path):
            print(f"Skipping (already done): {number} - {title}")
            continue
        print(f"Processing: {number} - {title}")

        result = model.transcribe(
            audio=f"audios/{audio}",
            language="hi",
            task="translate",
            word_timestamps=False,
        )

        chunks = []
        for segment in result["segments"]:
            chunk = {
                "number": number,
                "title": title,  # Uses the title extracted from the filename
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"].strip(),
            }
            chunks.append(chunk)

        chunks_with_metadata = {"chunks": chunks, "text": result["text"].strip()}

        # Save once per audio file (outside the segment loop)
        with open(f"jsons/{number}_{title}.json", "w", encoding="utf-8") as f:
            json.dump(chunks_with_metadata, f, indent=4)
