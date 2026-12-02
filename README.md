# Drone Video Lab: Real-Video Path (BLIP Captions)

A small stand-alone prototype that converts short video clips into frame descriptions using BLIP, saves them in the same JSON format as the main Drone Watch project, and runs simple alert rules on the generated descriptions.

This prototype explores the real-video path that was left out of the main project due to time constraints. It was built afterwards to experiment with OpenCV frame sampling and image captioning with BLIP.

## Why This Exists

The main project uses simulated frame descriptions. This prototype takes actual video clips, samples frames, generates captions, and passes those descriptions to a small rule-based processor.

It is a separate experiment—not a replacement for the main project’s telemetry-based pipeline.

## Features

- Samples video frames using OpenCV.
- Generates image captions with Salesforce BLIP.
- Saves frame descriptions and extracted images under `output/`.
- Supports a starting timestamp, location label, frame limit, and appending results.
- Runs simple rules and prints alert results.

## Requirements

- Python 3.13
- OpenCV
- Transformers
- PyTorch
- Pillow
- A video clip in the `videos/` folder

Install dependencies:

```bash
pip install -r requirements.txt
```

The first run downloads the BLIP model weights, approximately 1 GB. The model runs on CPU in this setup.

## How to Run

Place a video in the `videos/` folder, then run:

```bash
python video_to_frames.py videos/gate.mp4 --start-time 00:01 --location "Main Gate" --max-frames 8
python show_results.py
```

To process another clip and append its frames to the existing output:

```bash
python video_to_frames.py videos/parking.mp4 --start-time 12:00 --location "Parking Area" --max-frames 6 --append
python show_results.py
```

The output files are written to:

- `output/video_frames.json` — frame descriptions in JSON format
- `output/frames/` — sampled frame images

## How It Works

1. OpenCV samples one frame every 2 seconds.
2. BLIP (`Salesforce/blip-image-captioning-base`) generates a caption for each sampled frame.
3. A cleanup step removes model artifacts and normalizes selected words, such as mapping “people” to “person”.
4. Time, location, altitude, and position are simulated because stock clips do not contain the required drone telemetry.
5. `show_results.py` reads the generated JSON and runs two simple rules:
   - Person at the gate at night — HIGH
   - Same vehicle seen again — LOW

## Results

The following results were observed in the terminal runs:

| Clip | Frames processed | Observed result |
|---|---:|---|
| `gate.mp4` | 8 | One HIGH alert: person at Main Gate at night |
| `parking.mp4` | 6 | No alerts |
| `gate02.mp4` | 8 | No alerts |

For `gate.mp4`, BLIP generated captions including:

- “A person standing in front of a gate”
- “A person standing behind a gate with a cloudy sky in the background”

The `parking.mp4` captions included unrelated real-estate wording, such as “3 bedroom house for sale…”. This shows that the model can produce generic or incorrect captions for some scenes.

In the `gate.mp4` run, 8 frames were captioned in 36.4 seconds, averaging about 4.5 seconds per frame on CPU. The other runs also showed several seconds of processing time per frame.

## Weaknesses Observed

- **Caption quality:** BLIP sometimes produces generic, repetitive, or incorrect descriptions. In the parking clip, it generated real-estate listing text that did not describe the scene.
- **Small or distant subjects:** People and vehicles may be difficult for the captioning model to describe reliably when they occupy only a small part of the frame.
- **No object tracking:** The prototype does not track object identity across frames, so the same parked vehicle could be counted again if repeat-vehicle logic is applied.
- **Simulated telemetry:** Time, location, altitude, and position are supplied by the script rather than read from real drone telemetry.
- **CPU performance:** Caption generation takes several seconds per frame in the tested environment.
- **Simple rules:** The prototype uses a small set of rules and is not a complete surveillance or safety system.

## Credits

Video sources: [pixels.com](https://pixels.com) and [pixabay.com](https://pixabay.com).

Model: [Salesforce BLIP image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base).

Libraries: OpenCV, Transformers, PyTorch, and Pillow.