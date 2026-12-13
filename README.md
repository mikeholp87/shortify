# shortify

Long video in, vertical 9:16 Shorts out. A lean take on [openshorts](https://github.com/mutonby/openshorts): same core pipeline, one file.

```
ingest (yt-dlp) -> transcribe (faster-whisper, word timestamps) -> LLM picks moments
-> cuts snapped to word edges -> face-tracked 9:16 crop -> word-highlight captions + hook line
```

## Install as an agent skill (Claude Code, Codex, OpenCode, ...)

```bash
./install.sh          # symlinks skills/shortify into ~/.claude, ~/.codex, ~/.agents and ~/.config/opencode skills
./install.sh --copy   # copy instead of symlink
```

Then ask your agent: "use the shortify skill to make 5 shorts from <url or file>". The skill is `skills/shortify/SKILL.md` plus a self-contained `scripts/shortify.py` (deps install on first run through `uv`, no venv needed).

## Setup (standalone)

```bash
cd skills/shortify/scripts && uv run --script shortify.py --help   # deps resolve automatically
echo 'OPENROUTER_API_KEY=...' > .env.local   # or OPENCODE_API_KEY / GEMINI_API_KEY; read from the cwd, next to the script, or ~/.config/shortify/
# or a local model: export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:14b   (Ollama, LM Studio, vLLM...)
```

Needs `yt-dlp` (for URLs) and an `ffmpeg` built with libass (`FFMPEG=/path` to override; the brew build often lacks it).

## Use

```bash
uv run --script skills/shortify/scripts/shortify.py https://youtu.be/XXXX -n 5 -o out
uv run --script skills/shortify/scripts/shortify.py talk.mp4 --min 20 --max 45 --no-track
```

Output: `out/clip_NN_<title>.mp4` plus `out/clips.json` (start/end, score, title, TikTok/IG description, hook). The transcript is cached in `out/.work/`, so re-runs skip transcription.

Env knobs: `WHISPER_MODEL` (small), `WHISPER_DEVICE`/`WHISPER_COMPUTE` (cpu/int8; `cuda`/`float16`), `GEMINI_MODEL`, `OPENROUTER_MODEL`, `OPENCODE_MODEL`, `FONT`.

## Test

```bash
uv venv .venv && uv pip install -p .venv/bin/python -r requirements.txt pytest
.venv/bin/python -m pytest tests -q
```

## Not included (vs openshorts)

Web dashboard/API/queue, clip editor, split-screen and screencast layouts, active-speaker pick (largest face wins), GPU render path, AI dubbing, UGC actors, thumbnails, social posting, cloud/billing.
