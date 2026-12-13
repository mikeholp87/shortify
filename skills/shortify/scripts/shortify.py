#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["faster-whisper", "opencv-python-headless", "numpy"]
# ///
"""shortify: long video -> vertical 9:16 captioned clips.

    shortify.py <youtube-url | video-file> [-n 5] [-o out]

Pipeline: ingest (yt-dlp) -> transcribe (faster-whisper, word timestamps)
-> LLM picks moments -> snap cuts to word edges -> face-tracked 9:16 crop
-> burned word-highlight captions + hook line -> out/clip_NN_*.mp4 + clips.json
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

W, H = 1080, 1920
MIN_S, MAX_S = 15.0, 60.0
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_SHA = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- ingest ---

def find_ffmpeg():
    """First ffmpeg that has libass (the brew build often lacks it)."""
    for c in (os.environ.get("FFMPEG"), "/usr/bin/ffmpeg", shutil.which("ffmpeg")):
        if c and shutil.which(c):
            out = subprocess.run([c, "-hide_banner", "-filters"], capture_output=True, text=True).stdout
            if re.search(r"^\s*\S+\s+ass\s", out, re.M):
                return c
    sys.exit("need an ffmpeg built with libass (set FFMPEG=/path/to/ffmpeg)")


def ingest(src, work):
    if re.match(r"https?://", src):
        log("downloading...")
        subprocess.run(["yt-dlp", "--no-playlist", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b",
                        "--merge-output-format", "mp4", "-o", str(work / "source.%(ext)s"), "--", src],
                       check=True)
        return next(work.glob("source.*"))
    p = Path(src)
    if not p.is_file():
        sys.exit(f"not a file or http(s) URL: {src}")
    return p.resolve()


# ------------------------------------------------------------ transcribe ---

def transcribe(path, work):
    cache = work / "transcript.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from faster_whisper import WhisperModel
    log("transcribing (first run downloads the whisper model)...")
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "small"),
                         device=os.environ.get("WHISPER_DEVICE", "cpu"),
                         compute_type=os.environ.get("WHISPER_COMPUTE", "int8"))
    import numpy as np  # decode with our ffmpeg: faster-whisper's own PyAV path breaks on some av versions
    pcm = subprocess.run([find_ffmpeg(), "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    segs, info = model.transcribe(np.frombuffer(pcm, np.float32), beam_size=5, vad_filter=True,
                                  condition_on_previous_text=False, word_timestamps=True)
    words, segments = [], []
    for s in segs:
        segments.append({"s": round(s.start, 2), "e": round(s.end, 2), "t": s.text.strip()})
        words += [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3)}
                  for w in (s.words or []) if w.word.strip()]
    if not words:
        sys.exit("no speech found (silent videos are not supported)")
    t = {"language": info.language, "duration": round(info.duration, 2), "words": words, "segments": segments}
    cache.write_text(json.dumps(t))
    return t


# ------------------------------------------------------------------- LLM ---

PROMPT = """You are a senior short-form video editor. From the transcript below choose the {n} most
viral, self-contained moments for TikTok / Reels / YouTube Shorts.

Rules:
- Each clip is {lo:.0f}-{hi:.0f} seconds long. Times are absolute seconds from the start of the video.
- Start on the hook, end right after the payoff. Never start or end mid-sentence.
- No generic intros/outros or pure sponsor reads. Clips must not overlap.
- "hook" is a punchy on-screen line, max 10 words, in the SAME LANGUAGE as the transcript, no emojis.
- "score" is predicted virality, 0-100.

VIDEO_DURATION_SECONDS: {dur}

TRANSCRIPT (one line per segment, [start-end] text):
{text}

Return ONLY JSON, no markdown:
{{"clips": [{{"start": 12.34, "end": 37.9, "score": 87, "hook": "...",
  "title": "<YouTube Short title, max 100 chars>", "description": "<caption for TikTok/IG, with a CTA>"}}]}}
"""


def load_env(path=".env.local"):
    """KEY=value lines from .env.local in the cwd, next to this script or in ~/.config/shortify; real env vars win."""
    for d in (Path.cwd(), Path(__file__).resolve().parent, Path.home() / ".config" / "shortify"):
        f = d / path
        if f.is_file():
            for line in f.read_text().splitlines():
                k, sep, v = line.strip().partition("=")
                if sep and not k.startswith("#"):
                    os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def call_llm(prompt):
    """OpenCode Zen (OPENCODE_API_KEY), OpenRouter (OPENROUTER_API_KEY), any OpenAI-compatible server (LLM_BASE_URL, e.g. Ollama) or Gemini (GEMINI_API_KEY)."""
    env = os.environ
    if env.get("LLM_BASE_URL"):
        base, key, model = env["LLM_BASE_URL"], env.get("LLM_API_KEY", ""), env.get("LLM_MODEL", "qwen2.5:14b")
    elif env.get("OPENCODE_API_KEY"):  # OpenCode Zen (OPENCODE_BASE_URL=https://opencode.ai/zen/go/v1 for Go, coding agents only)
        base = env.get("OPENCODE_BASE_URL", "https://opencode.ai/zen/v1")
        key, model = env["OPENCODE_API_KEY"], env.get("OPENCODE_MODEL", "qwen3.8-flash")
    elif env.get("OPENROUTER_API_KEY"):
        base, key = "https://openrouter.ai/api/v1", env["OPENROUTER_API_KEY"]
        model = env.get("OPENROUTER_MODEL", "google/gemini-3.5-flash-lite")
    else:
        base = key = model = ""
    if base:
        url = base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json", "User-Agent": "shortify/1.0"}
        if key:
            headers["Authorization"] = "Bearer " + key
        bodies = [{"model": m.strip(), "temperature": 0.3,  # model may be "a,b,c": fallbacks
                   "max_tokens": int(env.get("LLM_MAX_TOKENS", 6000)),
                   "response_format": {"type": "json_object"},
                   "messages": [{"role": "user", "content": prompt}]} for m in model.split(",")]
        if "openrouter.ai" in base:  # picking clips needs no chain of thought; reasoning models otherwise burn the budget thinking
            for b in bodies:
                b["reasoning"] = {"enabled": False}
        get = lambda r: r["choices"][0]["message"]["content"]  # noqa: E731
    elif os.environ.get("GEMINI_API_KEY"):
        model = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"Content-Type": "application/json", "User-Agent": "shortify/1.0", "x-goog-api-key": os.environ["GEMINI_API_KEY"]}
        bodies = [{"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3}}]
        get = lambda r: r["candidates"][0]["content"]["parts"][0]["text"]  # noqa: E731
    else:
        sys.exit("set OPENCODE_API_KEY / OPENROUTER_API_KEY (.env.local), GEMINI_API_KEY, or LLM_BASE_URL (+ LLM_MODEL)")
    for i, body in enumerate(bodies):
        for attempt in (0, 1):
            req = urllib.request.Request(url, json.dumps(body).encode(), headers)
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    text = get(json.load(r))
                parse_json(text)  # empty / non-JSON answer from a weak or free model: try the next one
                return text
            except (ValueError, TypeError, KeyError, IndexError) as e:
                if i + 1 == len(bodies):
                    sys.exit(f"LLM returned no usable JSON ({type(e).__name__}); try another model")
                log(f"  {body.get('model')}: unusable answer, trying next model")
            except urllib.error.HTTPError as e:  # show the provider's reason (never the key)
                err = e.read().decode(errors="replace")
                if e.code == 400 and "mandatory" in err and attempt == 0 and "reasoning" in body:
                    body["reasoning"] = {"effort": "low"}  # model cannot think-off: keep it short instead
                    body["max_tokens"] = max(body["max_tokens"], 8000)
                    continue
                if i + 1 < len(bodies) and e.code in (404, 429, 500, 502, 503):  # rate-limited / gone: next fallback model
                    log(f"  {body.get('model')}: HTTP {e.code}, trying next model")
                    break
                sys.exit(f"LLM request failed: HTTP {e.code} {err[:300]}")
            break


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    return json.loads(text)


def snap(start, end, words, duration, lo=MIN_S, hi=MAX_S):
    """Move a cut to word edges (never mid-word); None if it cannot satisfy the length band."""
    s = min((w["s"] for w in words), key=lambda x: abs(x - start))
    e = min((w["e"] for w in words), key=lambda x: abs(x - end))
    s, e = max(0.0, s - 0.2), min(duration, e + 0.3)
    if e - s > hi:  # pull the end back to the last word that fits
        fits = [w["e"] + 0.3 for w in words if s < w["e"] and w["e"] + 0.3 - s <= hi]
        if not fits:
            return None
        e = max(fits)
    return (round(s, 2), round(e, 2)) if e - s >= lo else None


def refine(clips, words, duration, n, lo=MIN_S, hi=MAX_S):
    """Validate the model's clips, snap to words, drop overlaps (keep higher score), top n."""
    out = []
    for c in clips:
        try:
            cut = snap(float(c["start"]), float(c["end"]), words, duration, lo, hi)
            score = float(c.get("score", 0))
        except (KeyError, TypeError, ValueError):
            continue
        if cut:
            out.append({**c, "start": cut[0], "end": cut[1], "score": score})
    out.sort(key=lambda c: -c["score"])
    kept = []
    for c in out:
        span = c["end"] - c["start"]
        if all(min(c["end"], k["end"]) - max(c["start"], k["start"]) < 0.25 * span for k in kept):
            kept.append(c)
    return kept[:n]


def pick_clips(tr, n, lo, hi):
    text = "\n".join(f"[{s['s']:.1f}-{s['e']:.1f}] {s['t']}" for s in tr["segments"])
    # ponytail: one LLM pass over the whole transcript; window it if a local model's context is small
    raw = parse_json(call_llm(PROMPT.format(n=n + 2, lo=lo, hi=hi, dur=tr["duration"], text=text)))
    if isinstance(raw, dict):  # models sometimes drop the wrapper or rename the key
        raw = raw.get("clips") or raw.get("shorts") or next((v for v in raw.values() if isinstance(v, list)), [])
    clips = refine(raw, tr["words"], tr["duration"], n, lo, hi)
    if not clips:
        sys.exit("the model returned no usable clips")
    return clips


# --------------------------------------------------------- camera / faces ---

class Camera:
    """Heavy tripod: still inside a safe zone, slow pan outside it, and a big jump
    is only followed once it repeats (a lone outlier is detector noise)."""

    def __init__(self, vw, cw, fps=30.0, confirm=3):
        self.vw, self.cw, self.confirm = vw, cw, confirm
        self.cx = self.target = vw / 2
        self.safe = cw * 0.25
        self.k = 30.0 / max(fps, 1.0)  # speeds below are px/frame at 30 fps
        self.pend, self.n, self.first = None, 0, True

    def cut(self):
        """Scene cut: forget the old subject and jump straight to the next one."""
        self.pend, self.n, self.first = None, 0, True

    def update(self, cx):
        if self.first:
            self.first, self.target, self.cx = False, cx, cx
            return
        if abs(cx - self.target) > self.safe:
            if self.pend is not None and abs(cx - self.pend) <= self.safe:
                self.n += 1
            else:
                self.pend, self.n = cx, 1
            if self.n < self.confirm:
                return
        self.pend, self.n, self.target = None, 0, cx

    def step(self):
        d = self.target - self.cx
        if abs(d) > self.safe:
            v = (15 if abs(d) > self.cw * 0.5 else 3) * self.k
            self.cx = self.target if abs(d) <= v else self.cx + math.copysign(v, d)
        half = self.cw / 2
        self.cx = min(max(self.cx, half), self.vw - half)
        return int(self.cx - half)


class Faces:
    """YuNet face detector (small ONNX, fetched once into ~/.cache/shortify)."""

    def __init__(self):
        import cv2
        self.cv2 = cv2
        model = Path.home() / ".cache/shortify/yunet.onnx"
        if not model.exists() or hashlib.sha256(model.read_bytes()).hexdigest() != YUNET_SHA:
            model.parent.mkdir(parents=True, exist_ok=True)
            data = urllib.request.urlopen(YUNET_URL, timeout=60).read()
            if hashlib.sha256(data).hexdigest() != YUNET_SHA:
                raise RuntimeError("face model checksum mismatch")
            model.write_bytes(data)
        self.det = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.6)

    def centre_x(self, frame, near=None):
        """x of the main face, or None. Largest face, unless one near `near` is almost as big."""
        h, w = frame.shape[:2]
        s = min(1.0, 640 / w)
        small = self.cv2.resize(frame, (int(w * s), int(h * s))) if s < 1 else frame
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, f = self.det.detect(small)
        if f is None or not len(f):
            return None
        faces = [((x + fw / 2) / s, fw * fh) for x, _, fw, fh in f[:, :4]]
        biggest = max(a for _, a in faces)
        if near is not None:
            close = min((c for c in faces if c[1] >= 0.6 * biggest), key=lambda c: abs(c[0] - near))
            return close[0]
        return max(faces, key=lambda c: c[1])[0]


# --------------------------------------------------------------- captions ---

def ass_time(t):
    t = max(0.0, t)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass_text(s):
    s = re.sub(r"[^\w\s.,!?'\"%:;()\-$€£/&+@#*]", "", s)  # drops emoji / symbols the font can't draw
    return s.replace("{", "(").replace("}", ")").replace("\\", "").strip()


def build_ass(words, start, end, hook="", font="DejaVu Sans"):
    """Word-highlight captions (3 words at a time, active word gold) + a hook line for the first 3s."""
    ws = [dict(w, s=w["s"] - start, e=w["e"] - start) for w in words if w["s"] >= start - 0.05 and w["e"] <= end + 0.05]
    groups, cur = [], []
    for w in ws:
        if cur and (len(cur) == 3 or w["s"] - cur[-1]["e"] > 0.6):
            groups.append(cur)
            cur = []
        cur.append(w)
        if re.search(r"[.!?]$", w["w"]):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    lines = []
    for gi, g in enumerate(groups):
        limit = groups[gi + 1][0]["s"] if gi + 1 < len(groups) else g[-1]["e"] + 0.3
        for i, w in enumerate(g):
            t0 = w["s"]
            t1 = g[i + 1]["s"] if i + 1 < len(g) else min(w["e"] + 0.25, limit)
            text = " ".join(("{\\c&H0000D7FF&}%s{\\c&H00FFFFFF&}" if j == i else "%s") % ass_text(x["w"]).upper()
                            for j, x in enumerate(g))
            lines.append(f"Dialogue: 0,{ass_time(t0)},{ass_time(max(t1, t0 + 0.05))},Cap,,0,0,0,,{text}")
    hook = ass_text(hook)  # Hook style: BorderStyle 4 = one box around all lines (libass >= 0.17; older draws a thick outline)
    if hook:
        lines.append(f"Dialogue: 1,{ass_time(0)},{ass_time(min(3.5, end - start))},Hook,,0,0,0,,{{\\fad(150,150)}}{hook}")
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Cap,{font},80,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,7,2,2,60,60,520,1
Style: Hook,{font},60,&H00FFFFFF,&H00FFFFFF,&H00000000,&HB4000000,1,0,0,0,100,100,0,0,4,22,0,8,90,90,300,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
""" + "\n".join(lines) + "\n"


# ----------------------------------------------------------------- render ---

def render_clip(ff, src, clip, words, out, work, track=True, captions=True):
    import cv2
    src, out, work = Path(src).resolve(), Path(out).resolve(), Path(work).resolve()  # ffmpeg runs with cwd=work
    n = out.stem
    raw = work / f"{n}_raw.mp4"
    dur = clip["end"] - clip["start"]
    subprocess.run([ff, "-y", "-loglevel", "error", "-ss", f"{clip['start']}", "-i", str(src), "-t", f"{dur}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-c:a", "aac", str(raw)], check=True)

    cap = cv2.VideoCapture(str(raw))
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if vw * 16 > vh * 9:  # wider than 9:16: crop width, track x
        cw, ch, y0 = int(vh * 9 / 16) // 2 * 2, vh, 0
    else:                 # already vertical or narrower: centre-crop height, no tracking
        cw, ch = vw, int(vw * 16 / 9) // 2 * 2
        y0, track = (vh - ch) // 2, False
    cam, faces = Camera(vw, cw, fps), None
    if track and cw < vw:
        try:
            faces = Faces()
        except Exception as ex:  # offline first run etc.
            log(f"  face tracking off ({ex}); centre crop")

    vf = f"scale={W}:{H}:flags=lanczos,setsar=1"
    if captions:
        (work / f"{n}.ass").write_text(build_ass(words, clip["start"], clip["end"], clip.get("hook", ""),
                                                os.environ.get("FONT", "DejaVu Sans")))
        vf += f",ass={n}.ass"
    errlog = work / f"{n}.ffmpeg.log"
    enc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{cw}x{ch}", "-r", f"{fps:.5f}", "-i", "-", "-i", str(raw),
                            "-map", "0:v", "-map", "1:a?", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest",
                            "-movflags", "+faststart", str(out)],
                           stdin=subprocess.PIPE, stderr=errlog.open("w"), cwd=work)
    stride, i, prev, x1 = max(1, round(fps / 8)), 0, None, (vw - cw) // 2
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if faces is not None and i % stride == 0:
                thumb = cv2.cvtColor(cv2.resize(frame, (64, 36)), cv2.COLOR_BGR2GRAY).astype("int16")
                if prev is not None and abs(thumb - prev).mean() > 40:
                    cam.cut()
                prev = thumb
                cx = faces.centre_x(frame, cam.target)
                if cx is not None:
                    cam.update(cx)
            if faces is not None:
                x1 = cam.step()
            enc.stdin.write(frame[y0:y0 + ch, x1:x1 + cw].tobytes())
            i += 1
        enc.stdin.close()
    except BrokenPipeError:
        pass
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {errlog.read_text()[-400:]}")
    cap.release()
    raw.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="YouTube/http(s) URL or local video file")
    ap.add_argument("-n", "--clips", type=int, default=5)
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--min", type=float, default=MIN_S, dest="lo", help="min clip seconds")
    ap.add_argument("--max", type=float, default=MAX_S, dest="hi", help="max clip seconds")
    ap.add_argument("--no-captions", action="store_true")
    ap.add_argument("--no-track", action="store_true", help="centre crop instead of face tracking")
    a = ap.parse_args()
    load_env()

    ff = find_ffmpeg()
    out = Path(a.out)
    work = out / ".work"
    work.mkdir(parents=True, exist_ok=True)
    src = ingest(a.source, work)
    tr = transcribe(src, work)
    log(f"{tr['duration']:.0f}s, {len(tr['words'])} words, language {tr['language']}; picking moments...")
    clips = pick_clips(tr, a.clips, a.lo, a.hi)

    meta = []
    for i, c in enumerate(clips, 1):
        slug = re.sub(r"[^a-z0-9]+", "-", str(c.get("title", "")).lower()).strip("-")[:40]
        f = out / f"clip_{i:02d}_{slug}.mp4" if slug else out / f"clip_{i:02d}.mp4"
        log(f"[{i}/{len(clips)}] {c['start']}-{c['end']}s score {c['score']:.0f}: {c.get('title', '')}")
        render_clip(ff, src, c, tr["words"], f, work, not a.no_track, not a.no_captions)
        meta.append({**c, "file": f.name})
    (out / "clips.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log(f"done: {len(meta)} clips in {out}/ (metadata in clips.json)")


if __name__ == "__main__":
    main()
