import os
import json
import subprocess
import pysrt
import re

def extract_chunks(video_url: str):
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    OUTPUT_DIR = os.path.join(BASE_DIR, "output")

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    command = [
        "yt-dlp",
        "--no-playlist",
        "--write-auto-sub",
        "--write-sub",
        "--sub-lang", "en",
        "--skip-download",
        "-o", f"{DATA_DIR}/%(id)s.%(ext)s",
        video_url
    ]
    subprocess.run(command, check=False)

    subtitle_files = [
        f for f in os.listdir(DATA_DIR)
        if f.endswith(".vtt") or f.endswith(".srt")
    ]

    if not subtitle_files:
        raise Exception("No subtitles found")

    subtitle_files.sort(
        key=lambda f: os.path.getmtime(os.path.join(DATA_DIR, f)),
        reverse=True
    )

    subtitle_file = os.path.join(DATA_DIR, subtitle_files[0])
    video_id = subtitle_files[0].split(".")[0]

    cache_file = os.path.join(OUTPUT_DIR, f"{video_id}_chunks.json")

    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    subs = pysrt.open(subtitle_file)

    def is_valid(text: str):
        return text and not text.startswith("[") and not re.match(r"^\(.*\)$", text)

    chunks = []

    MAX_CHUNK_DURATION = 45
    current_text = ""
    chunk_start = None
    last_end_time = None

    for sub in subs:
        text = sub.text.strip()
        if not is_valid(text):
            continue

        start_time = sub.start.ordinal / 1000
        end_time = sub.end.ordinal / 1000
        last_end_time = end_time

        if chunk_start is None:
            chunk_start = start_time

        current_text += " " + text

        if end_time - chunk_start >= MAX_CHUNK_DURATION:
            chunks.append({
                "start": round(chunk_start, 2),
                "end": round(end_time, 2),
                "text": current_text.strip()
            })
            current_text = ""
            chunk_start = None

    if current_text.strip() and chunk_start is not None:
        chunks.append({
            "start": round(chunk_start, 2),
            "end": round(last_end_time, 2),
            "text": current_text.strip()
        })

    if not chunks:
        raise Exception("No valid chunks created")

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4, ensure_ascii=False)

    return chunks
    
if __name__ == "__main__":
    url = input("Enter YouTube video URL: ").strip()
    chunks = extract_chunks(url)
    print(f"Total chunks: {len(chunks)}")
