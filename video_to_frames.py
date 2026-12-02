#!/usr/bin/env python3
"""
video_to_frames.py: turn a short video clip into frame descriptions (text).

Steps:
  1. OpenCV picks one frame every N seconds from the clip.
  2. BLIP (an image-captioning model) writes a caption for each frame.
  3. Telemetry is SIMULATED (time, location, altitude, position), because stock clips
     have no real drone data.
  4. The result is written as JSON in the same format as the main project's sample_data.json.

Example:
    python video_to_frames.py videos/gate.mp4 --start-time 00:01 --location "Main Gate"
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # hides a harmless Windows warning

import cv2

MODEL_NAME = "Salesforce/blip-image-captioning-base"

# BLIP sometimes uses words our rules do not look for.
# Map them to the simple words the rules know (person, car, truck, van).
NORMALIZE = [
    (r"\b(people|persons|men|women|boys|girls|children|child|boy|girl|kids?|"
     r"pedestrians?|guys?|workers?|someone|somebody)\b", "person"),
    (r"\b(cars|suvs?|jeeps?|taxis?|cabs?|automobiles?|vehicles?)\b", "car"),
    (r"\b(trucks|lorry|lorries)\b", "truck"),
    (r"\b(vans|minivans?)\b", "van"),
]


def parse_hhmm(text):
    """'00:01' -> 1 (minutes since midnight). Used as an argparse type."""
    m = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)", text)
    if not m:
        raise argparse.ArgumentTypeError("use HH:MM, for example 00:01")
    return int(m.group(1)) * 60 + int(m.group(2))


def minutes_to_hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def extract_frames(video_path, every_seconds, max_frames):
    """Read the video once and keep one frame every `every_seconds` seconds."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open the video: {video_path}\n"
            "Try an .mp4 file (H.264) with a simple file name and no special characters."
        )
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1:      # 0, NaN or nonsense: assume 25 fps
        fps = 25.0
    step = max(1, int(round(fps * every_seconds)))

    samples = []                              # (frame_number, seconds, image)
    index = 0
    while len(samples) < max_frames:
        ok, image = cap.read()
        if not ok:
            break
        if index % step == 0:
            samples.append((index, index / fps, image))
        index += 1
    cap.release()
    return samples


def save_jpg(image, path):
    """Save an image as JPG (works for any folder name on Windows)."""
    ok, buf = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Could not encode the frame as JPG")
    buf.tofile(str(path))


class Captioner:
    """Loads BLIP once and writes a caption for each frame."""

    def __init__(self):
        import torch
        from transformers import BlipProcessor, BlipForConditionalGeneration
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading BLIP ({MODEL_NAME}) on {self.device}. "
              "The first run downloads about 1 GB, so please wait...")
        self.processor = BlipProcessor.from_pretrained(MODEL_NAME)
        self.model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(self.device)
        self.model.eval()

    def caption(self, bgr_image):
        from PIL import Image
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)     # OpenCV is BGR, BLIP wants RGB
        pil = Image.fromarray(rgb)
        inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=30, num_beams=3)
        return self.processor.decode(out[0], skip_special_tokens=True)


def clean_caption(raw):
    """Remove BLIP artifacts ('arafed') and filler openings, tidy spaces."""
    text = re.sub(r"\bara(?:ffe|fed|fe)\b", " ", raw, flags=re.I)
    text = re.sub(r"^\s*there (?:is|are)\s+", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip(" .,")


def normalize(text):
    for pattern, replacement in NORMALIZE:
        text = re.sub(pattern, replacement, text, flags=re.I)
    return text


def finish(text):
    """Capitalise the first letter. An empty caption becomes a clear placeholder."""
    if not text:
        return "Empty scene, nothing visible"
    return text[:1].upper() + text[1:]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Caption a video clip frame by frame with BLIP.")
    ap.add_argument("video", help="path to the clip, for example videos/gate.mp4")
    ap.add_argument("--start-time", type=parse_hhmm, default="00:01",
                    help="simulated time of the first frame, HH:MM (default 00:01 = night)")
    ap.add_argument("--location", default="Main Gate", help="simulated location name")
    ap.add_argument("--altitude", type=float, default=25.0, help="simulated altitude in metres")
    ap.add_argument("--every-seconds", type=float, default=2.0, help="one frame every N seconds")
    ap.add_argument("--max-frames", type=int, default=8, help="most frames to caption")
    ap.add_argument("--out", default="output/video_frames.json", help="output JSON file")
    ap.add_argument("--frames-dir", default="output/frames", help="folder for the saved JPGs")
    ap.add_argument("--append", action="store_true",
                    help="add to the existing JSON instead of replacing it")
    args = ap.parse_args(argv)

    if args.every_seconds <= 0 or args.max_frames < 1:
        ap.error("--every-seconds must be above 0 and --max-frames at least 1")

    video = Path(args.video)
    if not video.exists():
        print(f"Video not found: {video}\nPut a clip in the videos folder and pass its path.")
        return 1

    # Simulated clock: one frame per minute. Stop before midnight so the order stays correct.
    max_frames = min(args.max_frames, 1440 - args.start_time)
    if max_frames < args.max_frames:
        print(f"Note: only {max_frames} frames fit before 23:59 from this start time.")

    samples = extract_frames(video, args.every_seconds, max_frames)
    if not samples:
        print("No frames could be read from this video.")
        return 1
    print(f"Picked {len(samples)} frames from {video.name}.")

    out_path = Path(args.out)
    frames_dir = Path(args.frames_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    existing = []
    if args.append and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if not isinstance(existing, list):
            print(f"{out_path} is not a JSON list, cannot append.")
            return 1
    next_id = max((e.get("frame_id", 0) for e in existing), default=0) + 1

    captioner = Captioner()
    entries = []
    started = time.time()
    print("\nframe | time  | location | description\n" + "-" * 70)

    for i, (frame_no, seconds, image) in enumerate(samples):
        t0 = time.time()
        raw = captioner.caption(image)
        spent = time.time() - t0

        cleaned = clean_caption(raw)
        normalized = normalize(cleaned)
        description = finish(normalized)

        n = len(existing) + i                    # global index, so positions keep drifting on append
        entry = {
            "frame_id": next_id + i,
            "time": minutes_to_hhmm(args.start_time + i),
            "location": args.location,
            "altitude_m": args.altitude,
            "position": {"x": round(10 + 0.5 * n, 1), "y": round(8 + 0.3 * n, 1)},
            "description": description,
            # Extra keys for the demo and the report. The main project ignores unknown keys.
            "caption_raw": raw,
            "source": f"{video.name} at {seconds:.1f}s",
        }
        entries.append(entry)

        jpg = frames_dir / f"{video.stem}_{frame_no:05d}.jpg"
        save_jpg(image, jpg)

        print(f"{entry['frame_id']:>5} | {entry['time']} | {args.location} | {description}  ({spent:.1f}s)")
        if normalized != cleaned:
            print(f"        BLIP said: {raw}")

    out_path.write_text(json.dumps(existing + entries, indent=2), encoding="utf-8")

    total = time.time() - started
    print("-" * 70)
    print(f"Captioned {len(entries)} frames in {total:.1f}s ({total / len(entries):.1f}s per frame).")
    print(f"JSON written to {out_path} ({len(existing) + len(entries)} frames in total).")
    print(f"Frame images saved in {frames_dir}.")
    print("Note: time, location, altitude and position are simulated (stock clips have no telemetry).")
    return 0


if __name__ == "__main__":
    sys.exit(main())