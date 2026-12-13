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
- `--no-track` centre crop instead of face tracking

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

## After it runs

Read `<out>/clips.json` and give the user a short list: file, start-end, score, title, hook. The `description` field is a ready-to-paste TikTok/Instagram caption. To QA a clip, grab a frame: `ffmpeg -ss 2 -i clip.mp4 -frames:v 1 f.png`.

## Known limits

- Two-person wide shots: the largest face wins, so the crop can sit between speakers or cut one off.
- Silent videos fail (no speech to clip by).
- The whole transcript goes to the model in one request; a small local model's context may overflow on very long videos.
- Hook box uses ASS BorderStyle 4 (libass >= 0.17); older libass draws a thick outline instead.
