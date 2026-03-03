"""
ElevenLabs Speech-to-Text → VTT batch processor
- Reads API key from .env
- Processes every take folder and every audio file inside it
- Saves .vtt next to each audio file
- Skips files that already have a .vtt

Requirements: pip install requests python-dotenv
"""

import os
import requests
from datetime import timedelta
from dotenv import load_dotenv

# ── Load API key from .env ─────────────────────────────────────────────────────
load_dotenv()
API_KEY = os.getenv("ELEVENLABS_API_KEY")
if not API_KEY:
    raise EnvironmentError("❌ ELEVENLABS_API_KEY not found in .env file.")

# ── Config ─────────────────────────────────────────────────────────────────────
RECORDINGS_PATH = r"C:\Users\user\Desktop\sandbox\audio\test_structure"   # ← change this to your path

API_URL  = "https://api.elevenlabs.io/v1/speech-to-text"
MODEL_ID = "scribe_v2"

SUPPORTED_FORMATS = {".mp3", ".wav", ".m4a", ".aac", ".flac"}

# ── Transcription settings ─────────────────────────────────────────────────────
NUM_SPEAKERS          = None    # int or None (auto-detect)
TAG_AUDIO_EVENTS      = True    # tag non-speech sounds (laughter, applause…)
DIARIZATION_THRESHOLD = None    # float 0.0–1.0 or None (auto, ~0.22)
                                # ↑ higher = fewer speakers / lower = more speakers

ALLOW_RENAME = True             # ← comment this line out to skip the rename session


# ── Helpers ────────────────────────────────────────────────────────────────────

def fmt_time(seconds: float) -> str:
    """Convert seconds to VTT timestamp (HH:MM:SS.mmm)."""
    td = timedelta(seconds=seconds)
    total_s = int(td.total_seconds())
    ms = int((seconds - int(seconds)) * 1000)
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02}:{m:02}:{s:02}.{ms:03}"


def transcribe(audio_path: str) -> dict:
    """Send audio to ElevenLabs and return the raw JSON response."""
    print(f"   📤 Uploading '{os.path.basename(audio_path)}'…")

    data = {
        "model_id":         MODEL_ID,
        "diarize":          "true",
        "tag_audio_events": str(TAG_AUDIO_EVENTS).lower(),
    }
    if NUM_SPEAKERS is not None:
        data["num_speakers"] = str(NUM_SPEAKERS)
    if DIARIZATION_THRESHOLD is not None:
        data["diarization_threshold"] = str(DIARIZATION_THRESHOLD)

    with open(audio_path, "rb") as f:
        resp = requests.post(
            API_URL,
            headers={"xi-api-key": API_KEY},
            files={"file": f},
            data=data,
        )

    resp.raise_for_status()
    print(f"   ✅ Transcription received.")
    return resp.json()


def collect_speakers(words: list) -> list:
    """Return unique speaker IDs in order of first appearance."""
    seen, order = set(), []
    for w in words:
        spk = w.get("speaker_id")
        if spk and spk not in seen:
            seen.add(spk)
            order.append(spk)
    return order


def prompt_for_labels(speakers: list, existing: dict = None) -> dict:
    """Ask the user to name each speaker. Enter = keep default."""
    print(f"   🎙️  Speakers detected: {speakers}")
    print("      Press Enter to keep the default label.\n")
    labels = {}
    for spk in speakers:
        default = (existing or {}).get(spk, spk)
        raw = input(f"      Name for {spk} [{default}]: ").strip()
        labels[spk] = raw if raw else default
    return labels


def build_segments(words: list, labels: dict) -> list:
    """Group consecutive words by speaker into segments."""
    segments, cur = [], None

    for w in words:
        spk   = w.get("speaker_id")
        text  = w.get("text", "").strip()
        start = w.get("start", 0.0)
        end   = w.get("end", start)

        if spk is None:
            if cur:
                segments.append(cur)
                cur = None
            segments.append({"speaker": None, "label": "", "start": start, "end": end, "text": text})
            continue

        label = labels.get(spk, spk)
        if cur and cur["speaker"] == spk:
            cur["end"]   = end
            cur["text"] += " " + text
        else:
            if cur:
                segments.append(cur)
            cur = {"speaker": spk, "label": label, "start": start, "end": end, "text": text}

    if cur:
        segments.append(cur)
    return segments


def write_vtt(segments: list, out_path: str):
    """Write segments to a VTT file."""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for i, seg in enumerate(segments, 1):
            start = fmt_time(seg["start"])
            end   = fmt_time(seg["end"])
            line  = f"<v {seg['label']}>{seg['text']}" if seg["speaker"] else f"[{seg['text']}]"
            f.write(f"{i}\n{start} --> {end}\n{line}\n\n")
    print(f"   💾 Saved → {out_path}")


def preview(segments: list, n: int = 4):
    """Print the first n segments for a quick sanity check."""
    print(f"\n   📋 Preview (first {n} cues):")
    for seg in segments[:n]:
        t = f"{fmt_time(seg['start'])} → {fmt_time(seg['end'])}"
        if seg["speaker"]:
            print(f"      [{t}] {seg['label']}: {seg['text'][:80]}")
        else:
            print(f"      [{t}] 🔔 {seg['text']}")
    print()


def process_audio_file(audio_path: str, processed: list):
    """Full pipeline for a single audio file. Appends result to processed list."""
    vtt_path = os.path.splitext(audio_path)[0] + ".vtt"

    if os.path.exists(vtt_path):
        print(f"   ⏭️  Skipping (VTT already exists): {os.path.basename(audio_path)}")
        return

    try:
        result   = transcribe(audio_path)
        words    = result.get("words", [])
        speakers = collect_speakers(words)

        if not speakers:
            print("   ⚠️  No speakers detected — writing VTT without labels.")

        labels = {spk: spk for spk in speakers}  # default: keep speaker_0, speaker_1…
        segments = build_segments(words, labels)
        preview(segments)
        write_vtt(segments, vtt_path)

        # Store everything needed for a later rename
        processed.append({
            "audio_path": audio_path,
            "vtt_path":   vtt_path,
            "words":      words,
            "speakers":   speakers,
            "labels":     labels,
        })

    except requests.HTTPError as e:
        print(f"   ❌ API error for '{os.path.basename(audio_path)}': {e}")
    except Exception as e:
        print(f"   ❌ Unexpected error for '{os.path.basename(audio_path)}': {e}")


def rename_session(processed: list):
    """After all files are done, let the user rename speakers in any file."""
    if not processed:
        return

    while True:
        print("\n🔄 Rename speakers session")
        print("   0) Exit — I'm done")
        for i, entry in enumerate(processed, 1):
            rel = os.path.relpath(entry["audio_path"], RECORDINGS_PATH)
            print(f"   {i}) {rel}  →  {entry['labels']}")

        choice = input("\n   Pick a file number to rename (or 0 to exit): ").strip()
        if choice == "0" or not choice:
            break
        if not choice.isdigit() or not (1 <= int(choice) <= len(processed)):
            print("   ⚠️  Invalid choice, try again.")
            continue

        entry = processed[int(choice) - 1]

        if not entry["speakers"]:
            print("   ⚠️  No speakers were detected in this file, nothing to rename.")
            continue

        entry["labels"]   = prompt_for_labels(entry["speakers"], existing=entry["labels"])
        segments          = build_segments(entry["words"], entry["labels"])
        preview(segments)
        write_vtt(segments, entry["vtt_path"])
        print(f"   ✅ '{os.path.basename(entry['vtt_path'])}' updated.")


# ── Main batch loop ────────────────────────────────────────────────────────────

def main():
    if not os.path.isdir(RECORDINGS_PATH):
        raise NotADirectoryError(f"❌ Path not found: {RECORDINGS_PATH}")

    # Collect all take folders (direct subfolders of RECORDINGS_PATH)
    take_folders = sorted([
        os.path.join(RECORDINGS_PATH, d)
        for d in os.listdir(RECORDINGS_PATH)
        if os.path.isdir(os.path.join(RECORDINGS_PATH, d))
    ])

    if not take_folders:
        print("⚠️  No take folders found inside the recordings path.")
        return

    print(f"\n🗂️  Found {len(take_folders)} take folder(s) in: {RECORDINGS_PATH}\n")

    processed = []  # keeps words + labels for every file, used in rename session

    for take_folder in take_folders:
        take_name = os.path.basename(take_folder)

        audio_files = sorted([
            os.path.join(take_folder, f)
            for f in os.listdir(take_folder)
            if os.path.splitext(f)[1].lower() in SUPPORTED_FORMATS
        ])

        if not audio_files:
            print(f"📁 [{take_name}] — no supported audio files, skipping.\n")
            continue

        print(f"📁 [{take_name}] — {len(audio_files)} audio file(s) to process:")

        for audio_path in audio_files:
            print(f"\n  🎵 {os.path.basename(audio_path)}")
            process_audio_file(audio_path, processed)

        print(f"\n✅ [{take_name}] done.\n{'─'*50}\n")

    print("🎉 All takes processed!")

    # Rename session — comment out ALLOW_RENAME at the top to skip this entirely
    if processed and 'ALLOW_RENAME' in globals():
        rename_session(processed)


if __name__ == "__main__":
    main()