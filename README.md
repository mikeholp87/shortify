# Shortify: free AI clipper for YouTube Shorts and TikTok

[![License](https://img.shields.io/github/license/mikeholp87/shortify)](https://github.com/mikeholp87/shortify/blob/main/LICENSE)

**Website:** <https://mikeholp87.github.io/shortify/>

Long video in, vertical 9:16 Shorts out. Shortify turns a podcast, tutorial,
webinar or stream into clips for YouTube Shorts, Instagram Reels and TikTok: it
transcribes the video, lets an LLM pick the strongest moments, snaps every cut to
word boundaries, face-tracks a 9:16 crop and burns in word-highlight captions plus
a hook line. One Python script, run from a terminal or by an AI coding agent. A
lean take on [OpenShorts](https://github.com/mutonby/openshorts): same core
pipeline, one file.

```
ingest (yt-dlp) -> transcribe (faster-whisper, word timestamps) -> LLM picks moments
-> cuts snapped to word edges -> face-tracked 9:16 crop -> word-highlight captions + hook line
```

## Requirements

- `ffmpeg` built with libass (Debian's is; the Homebrew build often is not). Set
  `FFMPEG=/path/to/ffmpeg` to override. The script prefers `/usr/bin/ffmpeg`.
- [`uv`](https://docs.astral.sh/uv/) to run the script. Python dependencies
  (`faster-whisper`, `opencv-python-headless`, `numpy`) install on first run, with no
  virtual environment to set up.
- `yt-dlp` for URLs.
- One LLM provider (see [LLM providers](#llm-providers)).

```sh
sudo apt install ffmpeg git
curl -LsSf https://astral.sh/uv/install.sh | sh
uv tool install yt-dlp
```

## Install as an agent skill

Works with Claude Code, Codex, OpenCode and other agents that read `SKILL.md` folders.

```sh
git clone https://github.com/mikeholp87/shortify
cd shortify
./install.sh          # symlinks skills/shortify into ~/.claude, ~/.codex, ~/.agents and ~/.config/opencode skills
./install.sh --copy   # copy instead of symlink
```

Only skill folders that already exist are touched. Then ask your agent: "use the
shortify skill to make 5 shorts from <url or file>". The skill is
`skills/shortify/SKILL.md` plus the self-contained `scripts/shortify.py`.

## Usage

```sh
uv run --script skills/shortify/scripts/shortify.py https://youtu.be/VIDEO_ID -n 5 -o out
uv run --script skills/shortify/scripts/shortify.py talk.mp4 --min 20 --max 45 --no-track
```

| flag            | what it does                                         |
|-----------------|------------------------------------------------------|
| `-n N`          | clips to make (default 5)                            |
| `-o DIR`        | output folder (default `out`)                        |
| `--min S`       | minimum clip length in seconds (default 15)          |
| `--max S`       | maximum clip length in seconds (default 60)          |
| `--no-captions` | skip burned captions and the hook line               |
| `--no-track`    | centre crop instead of face tracking                 |
| `--vocab "A, B"`| names/brands to respell in captions (e.g. `"GoHighLevel, GrokBot"`) |
| `--layout L`    | `auto` (default), `track` or `screen`                |
| `--res R`       | `native` (default) or `WxH`, e.g. `1512x2688` for 2.7K |
| `--openscreen F`| OpenScreen project file; the webcam half comes from its original full-res camera file (repeatable) |

Screen recordings with a webcam bubble get a 50/50 split: the screen on top
(following on-screen activity), the webcam centred on your face below.

Output: `out/clip_NN_<title>.mp4` (1080×1920 H.264 by default) plus `out/clips.json` with
start/end, score, title, hook and a ready-to-paste TikTok/Instagram description.
The transcript is cached in `out/.work/`, so a re-run with another `-n` or another
LLM skips transcription. A 10-minute video takes a few minutes on CPU; the first
run also downloads the whisper model.

## LLM providers

Set one as an environment variable or in a `.env.local` file, read from the current
directory, next to the script, or `~/.config/shortify/`. Real environment variables
win. The first provider found is used:

| provider                         | settings                                                    |
|----------------------------------|-------------------------------------------------------------|
| OpenAI-compatible server         | `LLM_BASE_URL`, `LLM_MODEL`, optional `LLM_API_KEY` (Ollama, LM Studio, vLLM) |
| OpenCode Zen                     | `OPENCODE_API_KEY`, optional `OPENCODE_MODEL`, `OPENCODE_BASE_URL` |
| OpenRouter                       | `OPENROUTER_API_KEY`, optional `OPENROUTER_MODEL`           |
| Google Gemini                    | `GEMINI_API_KEY`, optional `GEMINI_MODEL`                   |

```sh
mkdir -p ~/.config/shortify
echo 'OPENROUTER_API_KEY=your-key' > ~/.config/shortify/.env.local
# or a local model:
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:14b
```

A model setting may be a comma-separated list; models are tried in order when one
returns unusable JSON or is rate limited.

## Configuration

| variable          | default        | purpose                                  |
|-------------------|----------------|------------------------------------------|
| `WHISPER_MODEL`   | `small`        | faster-whisper model size                |
| `WHISPER_DEVICE`  | `cpu`          | `cuda` for an NVIDIA GPU                 |
| `WHISPER_COMPUTE` | `int8`         | `float16` with CUDA                      |
| `FONT`            | `DejaVu Sans`  | caption font                             |
| `FFMPEG`          | auto           | ffmpeg binary with libass                |
| `LLM_MAX_TOKENS`  | `6000`         | answer budget for OpenAI-compatible APIs |

## Development checks

```sh
uv venv .venv && uv pip install -p .venv/bin/python -r requirements.txt pytest
.venv/bin/python -m pytest tests -q
```

## Current limitations

- Two-person wide shots: the largest face wins, so the crop can sit between speakers
  or cut one off.
- Silent videos fail; moments are picked from speech.
- The whole transcript goes to the model in one request, so a small local model's
  context can overflow on a very long video.
- The hook box uses ASS BorderStyle 4 (libass 0.17 or newer); older libass draws a
  thick outline instead.
- Not included compared with OpenShorts: web dashboard, API and queue, clip editor,
  active-speaker detection, GPU render path, AI dubbing, thumbnails and social posting.

## Author

Built by [Mike Holp](https://www.ai-automation-station.com/about.html) with AI coding tools. See more build guides on [AI Automation Station](https://www.ai-automation-station.com/guides.html), and more projects at [github.com/mikeholp87](https://github.com/mikeholp87).
