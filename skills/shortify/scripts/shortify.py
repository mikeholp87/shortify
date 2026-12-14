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

def join_hyphens(words):
    """Whisper splits "built-in" into "built" + "-in" and "$4,500" into "$4" + ",500"; glue them back."""
    out = []
    for w in words:
        if out and re.match(r"(%|[,.]\d|-\w)", w["w"]):
            out[-1] = {**out[-1], "w": out[-1]["w"] + w["w"], "e": w["e"]}
        else:
            out.append(w)
    return out


def fix_vocab(words, vocab):
    """Respell names Whisper gets wrong ("Grockbot", "go -high level") as given in vocab ("GrokBot, GoHighLevel").
    Done after transcription: biasing Whisper itself (hotwords) made it drop and invent whole sentences."""
    import difflib
    key = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())  # noqa: E731
    terms = {key(t): t.strip() for t in vocab.split(",") if len(key(t)) >= 5}
    out, i = [], 0
    while i < len(words):
        for n in (3, 2, 1):
            grp = words[i:i + n]
            joined = "".join(w["w"] for w in grp)
            tail = re.search(r"('s)?[.,!?;:]*$", joined).group()  # keep possessive and punctuation
            k = key(joined[:len(joined) - len(tail)] if tail else joined)
            best = max(terms, key=lambda t: difflib.SequenceMatcher(None, k, t).ratio(), default=None)
            if len(grp) == n and best and difflib.SequenceMatcher(None, k, best).ratio() >= 0.88:
                out.append({"w": terms[best] + tail, "s": grp[0]["s"], "e": grp[-1]["e"]})
                i += n
                break
        else:
            out.append(words[i])
            i += 1
    return out


def transcribe(path, work, vocab=""):
    cache = work / "transcript.json"
    if cache.exists():
        t = json.loads(cache.read_text())
    else:
        t = _whisper(path)
        cache.write_text(json.dumps(t))
    words = join_hyphens(t["words"])
    return {**t, "words": fix_vocab(words, vocab) if vocab else words, "vocab": vocab}


def _whisper(path):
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
    return {"language": info.language, "duration": round(info.duration, 2), "words": words, "segments": segments}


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
                if attempt == 0:  # models sometimes emit broken JSON once; ask again before moving on
                    log(f"  {body.get('model')}: unusable answer, retrying")
                    continue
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
    if tr.get("vocab"):
        text += f"\n\n(Spell these names exactly like this in hook/title/description: {tr['vocab']})"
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

    def boxes(self, frame, max_w=640):
        """Face boxes (x, y, w, h) in full-frame pixels. Detect on a copy at most max_w wide."""
        h, w = frame.shape[:2]
        s = min(1.0, max_w / w)
        small = self.cv2.resize(frame, (int(w * s), int(h * s))) if s < 1 else frame
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, f = self.det.detect(small)
        return [] if f is None else [tuple(float(v) / s for v in b) for b in f[:, :4]]

    def centre_x(self, frame, near=None):
        """x of the main face, or None. Largest face, unless one near `near` is almost as big."""
        faces = [(x + fw / 2, fw * fh) for x, _, fw, fh in self.boxes(frame)]
        if not faces:
            return None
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


def build_ass(words, start, end, hook="", font="DejaVu Sans", seam=False):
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
Style: Cap,{font},80,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,7,2,{5 if seam else 2},60,60,{0 if seam else 520},1
Style: Hook,{font},60,&H00FFFFFF,&H00FFFFFF,&H00000000,&HB4000000,1,0,0,0,100,100,0,0,4,22,0,8,90,90,{90 if seam else 300},1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
""" + "\n".join(lines) + "\n"


# ----------------------------------------------------------------- render ---

def choose_layout(samples, vw, vh):
    """Pick 'track' (a person fills the shot) or 'screen' (screen recording / slides) from the face
    boxes seen in a few sampled frames. Returns (layout, webcam_box or None).
    ponytail: one layout per clip from ~8 samples; openshorts switches per scene."""
    hits = [max(b, key=lambda b: b[2] * b[3]) for b in samples if b]
    if len(hits) * 2 < len(samples):  # mostly no face: screen share, slides, b-roll
        return "screen", None
    x, y, w, h = (sorted(v)[len(v) // 2] for v in zip(*hits))  # median box
    cx, cy = x + w / 2, y + h / 2
    corner = (cx < 0.25 * vw or cx > 0.75 * vw) and (cy < 0.3 * vh or cy > 0.7 * vh)
    if h < 0.2 * vh and corner:  # small face in a corner: webcam bubble over a screen recording
        return "screen", (x, y, w, h)
    return "track", None


def cam_crop(box, vw, vh, aspect=1.0, pad=1.75, centre=False, min_pad=2.0):
    """Crop (w, h, x0, y0) of the given aspect around a face, clamped to the frame, even sizes.
    centre=True shrinks the crop (down to min_pad x face height) until it fits without hitting a frame
    edge, so the face stays centred instead of sliding off-centre when the person sits low or to a side."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2 + 0.05 * h  # a touch lower: shoulders in, eyes just above centre
    ch = min(h * pad, vh, vw / aspect)
    if centre:
        room = min(2 * min(cy, vh - cy), 2 * min(cx, vw - cx) / aspect)
        ch = max(min(ch, room), min(h * min_pad, ch))
    cw = int(ch * aspect) // 2 * 2
    ch = int(ch) // 2 * 2
    x0 = int(min(max(cx - cw / 2, 0), vw - cw)) // 2 * 2
    y0 = int(min(max(cy - ch / 2, 0), vh - ch)) // 2 * 2
    return cw, ch, x0, y0


def fit_crop(vw, vh, aspect):
    """Largest (w, h) of the given aspect that fits the frame, even sizes."""
    if vw / vh > aspect:
        return int(vh * aspect) // 2 * 2, vh // 2 * 2
    return vw // 2 * 2, int(vw / aspect) // 2 * 2


def activity_x(prev, gray, crop_w, mask=None, thresh=25):
    """Where to centre a crop_w-wide window (all in gray's pixels) on what changed on screen, or None.
    Narrow change (cursor, one field): centre on it. Wide change (text streaming in, scrolling):
    line starts matter most, so put the change's left edge just inside the window."""
    import numpy as np
    d = abs(gray.astype("int16") - prev.astype("int16")) > thresh
    if mask is not None:
        d[mask] = False
    cols = d.sum(0)
    total = cols.sum()
    if total < 20:
        return None
    cum = np.cumsum(cols) / total
    lo, hi = int(np.searchsorted(cum, 0.1)), int(np.searchsorted(cum, 0.9))
    if hi - lo < 0.6 * crop_w:
        return (lo + hi) / 2
    return lo - 0.04 * crop_w + crop_w / 2


def out_size(res, vw, vh):
    """'native' -> 9:16 at the source's short side (min 1080); 'WxH' -> as given. Even sizes."""
    if res and res != "native":
        w, h = (int(v) for v in res.lower().split("x"))
        return w // 2 * 2, h // 2 * 2
    w = max(1080, min(vw, vh)) // 2 * 2
    return w, int(w * 16 / 9) // 2 * 2


# ------------------------------------------------- original webcam (OpenScreen) ---

def load_openscreen(projects):
    """[(screen recording with audio, original webcam video, webcam offset s)] from OpenScreen project files.
    OpenScreen exports shrink the webcam to a small bubble; the raw webcam file is full 1440p."""
    cams = []
    for p in projects:
        for a in json.loads(Path(p).read_text()).get("assets", []):
            ct = a.get("cameraTrack") or {}
            if a.get("originalPath") and ct.get("sourcePath") and Path(ct["sourcePath"]).exists():
                cams.append((a["originalPath"], ct["sourcePath"], -float(ct.get("offsetMs", 0)) / 1000))
    return cams


def pcm(ff, path, start=None, dur=None, rate=4000):
    import numpy as np
    seek = (["-ss", f"{start:.3f}"] if start is not None else []) + (["-t", f"{dur:.3f}"] if dur else [])
    out = subprocess.run([ff, "-loglevel", "error", *seek, "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32)


def locate(chunk, ref, cache):
    """(sample offset, normalised score) of chunk inside ref, by FFT cross-correlation."""
    import numpy as np
    nfft = 1 << (len(ref) + len(chunk) - 1).bit_length()
    if nfft not in cache:
        cache[nfft] = np.fft.rfft(ref, nfft)
    c = np.fft.irfft(cache[nfft] * np.conj(np.fft.rfft(chunk, nfft)), nfft)[:len(ref) - len(chunk) + 1]
    k = int(np.argmax(c))
    return k, float(c[k] / (np.linalg.norm(chunk) * np.linalg.norm(ref[k:k + len(chunk)]) + 1e-9))


def map_to_recordings(clip_pcm, refs, rate=4000, step=3.0, min_score=0.5):
    """Map clip time -> recording time: [(t0, t1, ref index, ref t at t0)], covering the whole clip.
    Each `step`-second chunk is found by audio; chunks that agree merge, so a trim shows as a new segment.
    Cut points are then refined to 0.25 s."""
    import numpy as np
    n, dur = int(step * rate), len(clip_pcm) / rate
    segs = []
    for k in range(int(np.ceil(len(clip_pcm) / n))):
        ch = clip_pcm[k * n:(k + 1) * n]
        if len(ch) < rate / 2 or np.linalg.norm(ch) < 1e-3:
            continue  # silence: the neighbours cover it
        ch = np.pad(ch, (0, n - len(ch)))
        i, (off, score) = max(((i, locate(ch, r, c)) for i, (r, c) in enumerate(refs)), key=lambda x: x[1][1])
        if score < min_score:
            continue
        t0, rt = k * step, off / rate
        if segs and segs[-1][2] == i and abs((segs[-1][3] - segs[-1][0]) - (rt - t0)) < 0.08:
            segs[-1][1] = min(dur, t0 + step)
        else:
            segs.append([t0, min(dur, t0 + step), i, rt])
    if not segs:
        return []
    segs[0][3] -= segs[0][0]  # stretch to cover gaps: first from 0, each to the next, last to the end
    segs[0][0] = 0.0
    for a, b in zip(segs, segs[1:]):
        a[1] = b[0]
    segs[-1][1] = dur
    for a, b in zip(segs, segs[1:]):  # place each cut to 0.25 s: first point where b's alignment fits better
        tb, best = b[0], b[0]
        for t in np.arange(max(a[0], tb - step), min(b[1], tb + step) - 0.25, 0.25):
            fa = _fit(clip_pcm, refs[a[2]][0], t, a[3] + t - a[0], rate)
            fb = _fit(clip_pcm, refs[b[2]][0], t, b[3] + t - tb, rate)
            if fb > fa:
                best = float(t)
                break
        b[3] += best - tb
        a[1] = b[0] = best
    return [tuple(x) for x in segs]


def _fit(clip_pcm, ref, t, rt, rate, w=0.25):
    """How well clip audio at t (w seconds) matches ref at rt: normalised correlation, -1 if out of range."""
    import numpy as np
    ch = clip_pcm[int(t * rate):int((t + w) * rate)]
    k = int(rt * rate)
    seg = ref[k:k + len(ch)] if k >= 0 else ref[:0]
    if len(ch) == 0 or len(seg) < len(ch):
        return -1.0
    return float(np.dot(ch, seg) / (np.linalg.norm(ch) * np.linalg.norm(seg) + 1e-9))


def build_cam_video(ff, segs, cams, size, fps, work, name, faces):
    """Bottom-half video cut from the original webcam(s) along `segs`, face-cropped to `size`. None if no face."""
    import cv2
    crops = {}
    for t0, t1, i, rt in segs:
        if i in crops:
            continue
        cap = cv2.VideoCapture(cams[i][1])
        vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        boxes = []
        for f in (0.2, 0.5, 0.8):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, rt + cams[i][2] + f * (t1 - t0)) * 1000)
            ok, frame = cap.read()
            if ok and (b := faces.boxes(frame)):
                boxes.append(max(b, key=lambda b: b[2] * b[3]))
        cap.release()
        if not boxes:
            return None
        box = tuple(sorted(v)[len(v) // 2] for v in zip(*boxes))
        crops[i] = cam_crop(box, vw, vh, size[0] / size[1], pad=3.4, centre=True)
    inputs, parts = [], []
    for k, (t0, t1, i, rt) in enumerate(segs):
        cw, ch, x0, y0 = crops[i]
        inputs += ["-ss", f"{max(0.0, rt + cams[i][2]):.3f}", "-t", f"{t1 - t0:.3f}", "-i", cams[i][1]]
        parts.append(f"[{k}:v]crop={cw}:{ch}:{x0}:{y0},scale={size[0]}:{size[1]}:flags=lanczos,"
                     f"fps={fps:.5f},setpts=PTS-STARTPTS[s{k}]")
    graph = ";".join(parts) + ";" + "".join(f"[s{k}]" for k in range(len(segs))) + f"concat=n={len(segs)}:v=1:a=0[v]"
    out = work / f"{name}_cam.mp4"
    subprocess.run([ff, "-y", "-loglevel", "error", *inputs, "-filter_complex", graph, "-map", "[v]",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", str(out)], check=True)
    return out




def render_split(ff, cap, raw, out, work, vw, vh, fps, cam_box, ass_name, size=(W, H), cam_video=None):
    """Screen recording with a webcam bubble: top half = the screen, cropped and following on-screen
    activity; bottom half = the webcam enlarged. ponytail: activity = frame difference, not cursor tracking."""
    import cv2
    import numpy as np
    ow, half = size[0], size[1] // 2
    aspect = ow / half
    sw, sh = fit_crop(vw, vh, aspect)
    sy0 = (vh - sh) // 2
    ccw, cch, cx0, cy0 = cam_crop(cam_box, vw, vh, aspect)
    fx, fy, fw, fh = cam_box  # bubble around the face box: masked from activity, painted out of the screen
    side = max(fw, fh) * 4.0  # generous: the face can sit off-centre in the bubble, which also casts a shadow
    bx0, by0 = max(0, int(fx + fw / 2 - side / 2)), max(0, int(fy + fh / 2 - side / 2))
    bx1, by1 = min(vw, int(bx0 + side)), min(vh, int(by0 + side))
    if fx + fw / 2 > vw / 2:  # the bubble sits in a corner: reach that corner's edges
        bx1 = vw
    else:
        bx0 = 0
    if fy + fh / 2 > vh / 2:
        by1 = vh
    else:
        by0 = 0
    gw = 320
    gh = int(gw * vh / vw)
    mask = np.zeros((gh, gw), bool)
    mask[by0 * gh // vh:by1 * gh // vh + 1, bx0 * gw // vw:bx1 * gw // vw + 1] = True

    keep = max(1, round(fps / 30))  # 60 fps screen recordings render at 30
    cam = Camera(vw, sw, fps / keep)
    errlog = work / f"{out.stem}.ffmpeg.log"
    vf = "setsar=1" + (f",ass={ass_name}" if ass_name else "")
    enc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{ow}x{half * 2}", "-r", f"{fps / keep:.5f}", "-i", "-", "-i", str(raw),
                            "-map", "0:v", "-map", "1:a?", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest",
                            "-movflags", "+faststart", str(out)],
                           stdin=subprocess.PIPE, stderr=errlog.open("w"), cwd=work)
    stride, i, prev = max(1, round(fps / 6)), 0, None
    camcap, bot = (cv2.VideoCapture(str(cam_video)), None) if cam_video else (None, None)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (gw, gh))
                if prev is not None:
                    if abs(gray.astype("int16") - prev).mean() > 40:  # window switch / page change
                        cam.cut()
                    ax = activity_x(prev, gray, sw * gw / vw, mask)
                    if ax is not None:
                        cam.update(ax * vw / gw)
                prev = gray.astype("int16")
            if i % keep == 0:
                x1 = cam.step()
                scr = frame[sy0:sy0 + sh, x1:x1 + sw].copy()
                ox0, ox1 = max(bx0 - x1, 0), min(bx1 - x1, sw)  # bubble inside this crop: paint it out
                if ox0 < ox1 and by1 > sy0:
                    fill = frame[max(by0 - 4, 0), max(bx0 - 4, 0)].tolist()
                    cv2.rectangle(scr, (ox0, max(by0 - sy0, 0)), (ox1, min(by1 - sy0, sh)), fill, -1)
                top = cv2.resize(scr, (ow, half), interpolation=cv2.INTER_AREA)
                if camcap is not None:  # original webcam, already cut and sized; hold the last frame if short
                    ok, f = camcap.read()
                    bot = cv2.resize(f, (ow, half)) if ok and f.shape[:2] != (half, ow) else (f if ok else bot)
                if camcap is None or bot is None:
                    bot = cv2.resize(frame[cy0:cy0 + cch, cx0:cx0 + ccw], (ow, half), interpolation=cv2.INTER_CUBIC)
                enc.stdin.write(np.vstack((top, bot)).tobytes())
            i += 1
        enc.stdin.close()
    except BrokenPipeError:
        pass
    if camcap is not None:
        camcap.release()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {errlog.read_text()[-400:]}")


def render_screen(ff, raw, out, work, vw, vh, ass_name, size=(W, H)):
    """Screen recording without a webcam: whole screen fit to width over a blurred fill."""
    ow, oh = size
    sh = int(ow * vh / vw) // 2 * 2
    parts = ["[0:v]split=2[a][b]",
             f"[a]scale={ow}:{oh}:force_original_aspect_ratio=increase,crop={ow}:{oh},boxblur=25:3,eq=brightness=-0.25[bg]",
             f"[b]scale={ow}:{sh}:flags=lanczos[scr]",
             f"[bg][scr]overlay=0:{(oh - sh) // 2}[v0]"]
    last = "v0"
    if ass_name:
        parts.append(f"[v0]ass={ass_name}[v]")
        last = "v"
    errlog = work / f"{out.stem}.ffmpeg.log"
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(raw), "-filter_complex", ";".join(parts),
                        "-map", f"[{last}]", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)],
                       stderr=errlog.open("w"), cwd=work)
    if r.returncode:
        raise RuntimeError(f"ffmpeg failed: {errlog.read_text()[-400:]}")


def render_clip(ff, src, clip, words, out, work, track=True, captions=True, layout="auto", res="native",
                cams=None, refs=None):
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
    size = out_size(res, vw, vh)
    if vw * 16 > vh * 9:  # wider than 9:16: crop width, track x
        cw, ch, y0 = int(vh * 9 / 16) // 2 * 2, vh, 0
    else:                 # already vertical or narrower: centre-crop height, no tracking
        cw, ch = vw, int(vw * 16 / 9) // 2 * 2
        y0, track = (vh - ch) // 2, False
    cam, faces = Camera(vw, cw, fps), None
    if cw < vw and (track or layout == "auto"):
        try:
            faces = Faces()
        except Exception as ex:  # offline first run etc.
            log(f"  face detection off ({ex}); centre crop")

    cam_box = None
    if cw < vw and layout == "auto" and faces is not None:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        samples = []
        for k in range(8):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (k + 0.5) / 8))
            ok, frame = cap.read()
            if ok:  # 1280 wide: a webcam-bubble face is too small to find at 640
                samples.append(faces.boxes(frame, max_w=1280))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        layout, cam_box = choose_layout(samples, vw, vh)
    elif cw >= vw:
        layout = "track"
    log(f"  layout: {layout}{' + webcam' if cam_box else ''}")

    ass_name = None
    if captions:
        ass_name = f"{n}.ass"
        (work / ass_name).write_text(build_ass(words, clip["start"], clip["end"], clip.get("hook", ""),
                                               os.environ.get("FONT", "DejaVu Sans"), seam=bool(cam_box)))
    if layout == "screen":
        if cam_box:  # captions sit on the seam between screen and webcam
            cam_video = None
            if cams and refs:
                segs = map_to_recordings(pcm(ff, raw), refs)
                if segs:
                    keep = max(1, round(fps / 30))
                    cam_video = build_cam_video(ff, segs, cams, (size[0], size[1] // 2), fps / keep, work, n, faces)
                log(f"  webcam: {'original, ' + str(len(segs)) + ' segment(s)' if cam_video else 'bubble (no audio match)'}")
            render_split(ff, cap, raw, out, work, vw, vh, fps, cam_box, ass_name, size, cam_video)
            if cam_video:
                cam_video.unlink()
        else:
            render_screen(ff, raw, out, work, vw, vh, ass_name, size)
        cap.release()
        raw.unlink()
        return
    if not track:
        faces = None
    vf = f"scale={size[0]}:{size[1]}:flags=lanczos,setsar=1" + (f",ass={ass_name}" if ass_name else "")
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
    ap.add_argument("--vocab", default="", help='names/brands to respell in captions, e.g. "GoHighLevel, GrokBot"')
    ap.add_argument("--no-track", action="store_true", help="centre crop instead of face tracking")
    ap.add_argument("--layout", choices=["auto", "track", "screen"], default="auto",
                    help="auto: screen recordings get the screencast layout, people get a face-tracked crop")
    ap.add_argument("--res", default="native", help="output size: native (9:16 at the source's short side) or WxH, "
                    "e.g. 1512x2688 for 2.7K")
    ap.add_argument("--openscreen", action="append", default=[], metavar="PROJECT",
                    help="OpenScreen .openscreen project(s) of this export: the bottom half uses the original "
                    "full-res webcam instead of the export's small bubble (repeat for multi-recording exports)")
    a = ap.parse_args()
    load_env()

    ff = find_ffmpeg()
    out = Path(a.out)
    work = out / ".work"
    work.mkdir(parents=True, exist_ok=True)
    src = ingest(a.source, work)
    tr = transcribe(src, work, a.vocab)
    log(f"{tr['duration']:.0f}s, {len(tr['words'])} words, language {tr['language']}; picking moments...")
    clips = pick_clips(tr, a.clips, a.lo, a.hi)

    cams = load_openscreen(a.openscreen)
    refs = [(pcm(ff, rec), {}) for rec, _, _ in cams]  # recording audio, to find each clip in them
    if a.openscreen and not cams:
        log("  no usable webcam tracks in the OpenScreen project(s)")
    meta = []
    for i, c in enumerate(clips, 1):
        slug = re.sub(r"[^a-z0-9]+", "-", str(c.get("title", "")).lower()).strip("-")[:40]
        f = out / f"clip_{i:02d}_{slug}.mp4" if slug else out / f"clip_{i:02d}.mp4"
        log(f"[{i}/{len(clips)}] {c['start']}-{c['end']}s score {c['score']:.0f}: {c.get('title', '')}")
        render_clip(ff, src, c, tr["words"], f, work, not a.no_track, not a.no_captions, a.layout, a.res, cams, refs)
        meta.append({**c, "file": f.name})
    (out / "clips.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    log(f"done: {len(meta)} clips in {out}/ (metadata in clips.json)")


if __name__ == "__main__":
    main()
