---
name: shortify
description: Turn a long video (YouTube/http(s) URL or local file: podcast, tutorial, webinar, stream) into vertical 9:16 Shorts/Reels/TikTok clips. Transcribes with word timestamps, has an LLM pick the most viral moments, face-tracks a 9:16 crop, and burns in word-highlight captions plus a hook line. Use when the user wants to clip, cut, repurpose or "make shorts" from a video, or find the best moments of one.
---

# shortify

One script does the whole pipeline: ingest (yt-dlp) -> faster-whisper transcript -> LLM picks moments -> cuts snapped to word edges -> face-tracked 9:16 crop -> captions + hook -> `clip_NN_<title>.mp4` and `clips.json`.

## Run

```bash
uv run --script <skill-dir>/scripts/shortify.py "<url-or-file>" -n 5 -o out
```

`<skill-dir>` is the folder holding this SKILL.md. `uv` installs the Python deps on first run (no venv to set up). Flags:

- `-n N` clips to make (default 5)
- `-o DIR` output folder (default `out`; keep it outside the user's source-video folder)
- `--min S` / `--max S` clip length band in seconds (default 15 / 60)
- `--no-captions` skip burned captions and hook
- `--vocab "GoHighLevel, GrokBot"` names/brands to respell in captions (fuzzy-matched after transcription, so near-misses like "Grockbot" or "go high level" become "GrokBot"/"GoHighLevel"). Use it whenever the video is about named products; no re-transcription needed
- `--no-track` centre crop instead of face tracking
- `--layout auto|track|screen` (default auto). Auto picks per clip: a person filling the shot gets a face-tracked 9:16 crop; a screen recording with a small webcam bubble in a corner gets a 50/50 split (screen on top, cropped to follow the cursor/typing; webcam enlarged below; captions on the seam); a screen with no face is fit to width over a blurred fill
- `--res native|WxH` output size (default native = 9:16 at the source's short side). The user's Shorts standard is 2.7K: `--res 1512x2688`
- `--openscreen PROJECT.openscreen` (repeatable) for OpenScreen exports: the bottom half then uses the original 1440p webcam file instead of the export's tiny, blurry bubble. Each clip is located in the raw recordings by audio (trims handled), and the project's camera `offsetMs` is applied

A 10-minute video takes a few minutes on CPU (transcription dominates; the first run also downloads the whisper model). Run it in the background for anything long. The transcript is cached in `<out>/.work/`, so re-running with another `-n` or LLM skips transcription.

## Needs

- `ffmpeg` built with libass (`FFMPEG=/path/to/ffmpeg` to override; the script prefers `/usr/bin/ffmpeg`) and `yt-dlp` for URLs.
- One LLM provider, via env vars or a `.env.local` in the working directory (or `~/.config/shortify/.env.local`). First match wins:
  1. `LLM_BASE_URL` (+ `LLM_MODEL`, `LLM_API_KEY`): any OpenAI-compatible server, e.g. Ollama
  2. `OPENCODE_API_KEY` (+ `OPENCODE_MODEL`, `OPENCODE_BASE_URL`): OpenCode Zen. Needs account balance; the Go plan is for coding agents and wants an `x-opencode-session` header, so do not use it from this script
  3. `OPENROUTER_API_KEY` (+ `OPENROUTER_MODEL`)
  4. `GEMINI_API_KEY` (+ `GEMINI_MODEL`)
- Optional: `WHISPER_MODEL` (default `small`), `WHISPER_DEVICE`/`WHISPER_COMPUTE` (`cuda`/`float16`), `FONT`.

Never print, echo or commit key values. To check a key exists, list variable names only. If the chosen provider fails (402 balance, 404 dead model), say so and ask which provider to use instead of silently switching to another key.

## OpenScreen exports (screen tutorials with a webcam bubble)

Projects live in `~/.config/openscreen/projects/*.openscreen` (JSON: `project.title`, `assets[].originalPath`, `assets[].cameraTrack.sourcePath/offsetMs`). An export can join several recordings ("X" and "X Pt 2"); pass every project that went into it. Find them by title:

```bash
rg -l '"title": *"OpenBot Tutorial' ~/.config/openscreen/projects/*.openscreen
```

The log prints `webcam: original, N segment(s)` per clip when the match worked, or `bubble (no audio match)` when it fell back.

## After it runs

Read `<out>/clips.json` and give the user a short list: file, start-end, score, title, hook. The `description` field is a ready-to-paste TikTok/Instagram caption. To QA a clip, grab a frame: `ffmpeg -ss 2 -i clip.mp4 -frames:v 1 f.png`.

## Known limits

- Two-person wide shots: the largest face wins, so the crop can sit between speakers or cut one off.
- One layout per clip (from 8 sampled frames); a clip that cuts between a camera shot and a screen keeps one layout.
- The split layout crops the screen to ~63% of its width; very wide content can lose its right edge.
- Silent videos fail (no speech to clip by).
- The whole transcript goes to the model in one request; a small local model's context may overflow on very long videos.
- Hook box uses ASS BorderStyle 4 (libass >= 0.17); older libass draws a thick outline instead.
