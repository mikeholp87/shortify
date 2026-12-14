"""Run: .venv/bin/python -m pytest tests -q"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "skills/shortify/scripts"))
import shortify as sh  # noqa: E402

WORDS = [{"w": f"w{i}", "s": i * 0.5, "e": i * 0.5 + 0.4} for i in range(200)]  # 100s of speech


def test_snap_lands_on_word_edges_and_respects_bounds():
    s, e = sh.snap(10.1, 40.2, WORDS, 100)
    assert abs(s - (10.0 - 0.2)) < 1e-6 and abs(e - 40.7) < 1e-6   # word 20 start; word 80 ends 40.4, +0.3 pad
    assert sh.snap(10, 20, WORDS, 100) is None                              # under 15s
    s, e = sh.snap(10, 80, WORDS, 100)                                       # over 60s: end pulled back
    assert e - s <= 60


def test_refine_drops_overlap_keeps_best_and_bad_rows():
    raw = [{"start": 10, "end": 40, "score": 50}, {"start": 12, "end": 42, "score": 90},
           {"start": 60, "end": 85, "score": 70}, {"start": "x", "end": 1}, {"nope": 1}]
    got = sh.refine(raw, WORDS, 100, 5)
    assert [c["score"] for c in got] == [90, 70]
    assert len(sh.refine(raw, WORDS, 100, 1)) == 1


def test_parse_json_strips_fences():
    assert sh.parse_json('```json\n{"clips": []}\n```') == {"clips": []}


def test_camera_holds_in_safe_zone_and_needs_confirmation_for_jumps():
    cam = sh.Camera(1920, 608)
    cam.update(960)
    x0 = cam.step()
    cam.update(1000)                                   # inside safe zone: no move
    assert cam.step() == x0
    cam.update(1700)                                   # lone big jump: ignored
    cam.update(960)
    assert cam.target == 960
    for _ in range(3):                                 # repeated: followed
        cam.update(1700)
    assert cam.target == 1700
    before = cam.step()
    assert cam.step() > before                         # pans towards it
    cam.cut()
    cam.update(300)
    assert cam.cx == 300 or cam.step() <= 300          # cut snaps, clamped to frame


def test_ass_groups_highlights_and_cleans_text():
    words = [{"w": "Hello", "s": 10.0, "e": 10.4}, {"w": "{evil}", "s": 10.4, "e": 10.8},
             {"w": "world.", "s": 10.8, "e": 11.2}, {"w": "Next", "s": 12.0, "e": 12.4}]
    ass = sh.build_ass(words, 10.0, 13.0, "Wow 🤯 this {x}")
    assert ass.count("Dialogue: 0") == 4 and "{\\c&H0000D7FF&}HELLO" in ass
    assert "{evil}" not in ass and "🤯" not in ass and "Dialogue: 1" in ass
    assert sh.ass_time(3661.5) == "1:01:01.50"


def test_render_end_to_end_synthetic(tmp_path):
    ff = sh.find_ffmpeg()
    src = tmp_path / "src.mp4"
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", "4", "-c:v", "libx264", "-c:a", "aac",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    words = [{"w": "one", "s": 0.5, "e": 0.9}, {"w": "two", "s": 1.0, "e": 1.4}, {"w": "three", "s": 1.5, "e": 2.0}]
    out = tmp_path / "clip.mp4"
    sh.render_clip(ff, src, {"start": 0, "end": 3, "hook": "Test hook"}, words, out, tmp_path)
    probe = json.loads(subprocess.run(
        [ff.replace("ffmpeg", "ffprobe"), "-v", "error", "-show_entries", "stream=codec_type,width,height",
         "-of", "json", str(out)], capture_output=True, text=True, check=True).stdout)["streams"]
    kinds = {s["codec_type"] for s in probe}
    v = next(s for s in probe if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (1080, 1920) and kinds == {"video", "audio"}


def test_call_llm_request_shapes(monkeypatch):
    import io
    seen = {}

    def fake(req, timeout=0):
        seen["url"], seen["h"], seen["b"] = req.full_url, dict(req.header_items()), json.loads(req.data)
        body = seen.pop("reply")
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(sh.urllib.request, "urlopen", fake)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    seen["reply"] = {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}
    assert sh.call_llm("hi") == "{}" and seen["h"]["X-goog-api-key"] == "k" and "key=" not in seen["url"]
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1/")
    seen["reply"] = {"choices": [{"message": {"content": "{}"}}]}
    assert sh.call_llm("hi") == "{}" and seen["url"] == "http://localhost:11434/v1/chat/completions"


def test_pick_clips_accepts_bare_list_and_wrapped(monkeypatch):
    tr = {"duration": 100, "words": WORDS, "segments": [{"s": 0, "e": 5, "t": "x"}]}
    row = {"start": 10, "end": 40, "score": 80}
    for reply in (json.dumps([row]), json.dumps({"clips": [row]}), json.dumps({"shorts": [row]})):
        monkeypatch.setattr(sh, "call_llm", lambda p, r=reply: r)
        assert len(sh.pick_clips(tr, 3, 15, 60)) == 1


def test_render_with_relative_paths(tmp_path, monkeypatch):
    ff = sh.find_ffmpeg()
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25",
                    "-f", "lavfi", "-i", "sine", "-t", "3", "-pix_fmt", "yuv420p", str(tmp_path / "s.mp4")], check=True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "o" / ".work").mkdir(parents=True)
    sh.render_clip(ff, "s.mp4", {"start": 0, "end": 2}, [], Path("o/c.mp4"), Path("o/.work"))
    assert (tmp_path / "o" / "c.mp4").stat().st_size > 1000


def test_opencode_provider_selected(monkeypatch):
    import io
    seen = {}

    def fake(req, timeout=0):
        seen["url"], seen["h"] = req.full_url, dict(req.header_items())
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    monkeypatch.setattr(sh.urllib.request, "urlopen", fake)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    monkeypatch.setenv("OPENCODE_API_KEY", "oc")
    assert sh.call_llm("hi") == "{}"
    assert seen["url"] == "https://opencode.ai/zen/v1/chat/completions" and seen["h"]["Authorization"] == "Bearer oc"


def test_model_fallback_on_429(monkeypatch):
    import io
    import urllib.error
    models = []

    def fake(req, timeout=0):
        m = json.loads(req.data)["model"]
        models.append(m)
        if m == "a":
            raise urllib.error.HTTPError(req.full_url, 429, "x", {}, io.BytesIO(b"limited"))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    monkeypatch.setattr(sh.urllib.request, "urlopen", fake)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_MODEL", "a, b")
    assert sh.call_llm("hi") == "{}" and models == ["a", "b"]


def test_model_fallback_on_empty_answer(monkeypatch):
    import io
    answers = iter([None, "not json", '{"clips": []}'])

    def fake(req, timeout=0):
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": next(answers)}}]}).encode())

    monkeypatch.setattr(sh.urllib.request, "urlopen", fake)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_MODEL", "a,b,c")
    assert sh.call_llm("hi") == '{"clips": []}'


def test_single_model_retries_broken_json(monkeypatch):
    import io
    answers = iter(['[{"start": 1, "hook":', '{"clips": []}'])

    def fake(req, timeout=0):
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": next(answers)}}]}).encode())

    monkeypatch.setattr(sh.urllib.request, "urlopen", fake)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_MODEL", "a")
    assert sh.call_llm("hi") == '{"clips": []}'


def test_mandatory_reasoning_retries_with_low_effort(monkeypatch):
    import io
    import urllib.error
    seen = []

    def fake(req, timeout=0):
        body = json.loads(req.data)
        seen.append(body["reasoning"])
        if body["reasoning"] == {"enabled": False}:
            raise urllib.error.HTTPError(req.full_url, 400, "x", {}, io.BytesIO(b"Reasoning is mandatory for this endpoint"))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    monkeypatch.setattr(sh.urllib.request, "urlopen", fake)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_MODEL", "m")
    assert sh.call_llm("hi") == "{}" and seen == [{"enabled": False}, {"effort": "low"}]


def test_choose_layout():
    vw, vh = 2560, 1440
    bubble = [(2310.0, 1210.0, 110.0, 130.0)]          # small face, bottom-right corner
    host = [(1100.0, 300.0, 400.0, 480.0)]              # big centred face
    wide = [(450.0, 420.0, 120.0, 150.0)]                # small face but mid-height (podcast wide shot)
    assert sh.choose_layout([[], [], [], bubble], vw, vh) == ("screen", None)
    layout, box = sh.choose_layout([bubble] * 6 + [[]] * 2, vw, vh)
    assert layout == "screen" and box == bubble[0]
    assert sh.choose_layout([host] * 8, vw, vh) == ("track", None)
    assert sh.choose_layout([wide] * 8, vw, vh) == ("track", None)


def test_cam_crop_aspect_clamped_even():
    cw, ch, x0, y0 = sh.cam_crop((2400.0, 1300.0, 110.0, 130.0), 2560, 1440, 1080 / 960)
    assert cw % 2 == ch % 2 == x0 % 2 == y0 % 2 == 0
    assert x0 + cw <= 2560 and y0 + ch <= 1440 and abs(cw / ch - 1.125) < 0.02


def test_fit_crop_and_activity():
    import numpy as np
    assert sh.fit_crop(2560, 1440, 1.125) == (1620, 1440)
    assert sh.fit_crop(1080, 1920, 1.125) == (1080, 960)
    prev = np.zeros((90, 160), "uint8")
    cur = prev.copy()
    cur[40:50, 120:130] = 255                       # change on the right
    assert 120 <= sh.activity_x(prev, cur, 100) <= 130   # narrow change: centred on it
    mask = np.zeros_like(prev, bool)
    mask[:, 100:] = True                             # ... but masked (webcam bubble)
    assert sh.activity_x(prev, cur, 100, mask) is None
    wide = prev.copy()
    wide[40:50, 20:150] = 255                        # text streaming across: left edge just inside the window
    assert abs(sh.activity_x(prev, wide, 100) - (33 - 4 + 50)) <= 2


def test_render_screencast_layouts(tmp_path):
    import cv2
    ff = sh.find_ffmpeg()
    src = tmp_path / "s.mp4"
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=50",
                    "-f", "lavfi", "-i", "sine", "-t", "2", "-pix_fmt", "yuv420p", str(src)], check=True)
    (tmp_path / "c.ass").write_text(sh.build_ass([], 0, 2, "hook", seam=True))

    def dims(f):
        return json.loads(subprocess.run([ff.replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v",
                                          "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(f)],
                                         capture_output=True, text=True, check=True).stdout)["streams"][0]

    sh.render_screen(ff, src, tmp_path / "a.mp4", tmp_path, 1920, 1080, "c.ass")
    assert (dims(tmp_path / "a.mp4")["width"], dims(tmp_path / "a.mp4")["height"]) == (1080, 1920)
    cap = cv2.VideoCapture(str(src))
    sh.render_split(ff, cap, src, tmp_path / "b.mp4", tmp_path, 1920, 1080, 50.0, (1700.0, 880.0, 80.0, 100.0), "c.ass")
    d = dims(tmp_path / "b.mp4")
    assert (d["width"], d["height"], d["r_frame_rate"]) == (1080, 1920, "25/1")   # 50 fps source rendered at 25


def test_out_size():
    assert sh.out_size("native", 2560, 1440) == (1440, 2560)
    assert sh.out_size("native", 1280, 720) == (1080, 1920)
    assert sh.out_size("1512x2688", 1920, 1080) == (1512, 2688)


def test_map_to_recordings_finds_offsets_and_trims():
    import numpy as np
    rate = 4000
    rng = np.random.default_rng(0)
    rec_a = rng.standard_normal(rate * 120).astype(np.float32)          # 120 s "recording" A
    rec_b = rng.standard_normal(rate * 60).astype(np.float32)           # 60 s recording B
    # clip = A[30 s : 40 s] then (trim) A[50 s : 56 s] then B[10 s : 16 s]; cuts at 10 s and 16 s (not on 3 s chunks)
    clip = np.concatenate([rec_a[30 * rate:40 * rate], rec_a[50 * rate:56 * rate], rec_b[10 * rate:16 * rate]])
    segs = sh.map_to_recordings(clip, [(rec_a, {}), (rec_b, {})], rate)
    assert [(round(t0), round(t1), i, round(rt, 2)) for t0, t1, i, rt in segs] == \
        [(0, 10, 0, 30.0), (10, 16, 0, 50.0), (16, 22, 1, 10.0)]


def test_load_openscreen(tmp_path):
    cam = tmp_path / "rec-webcam.webm"
    cam.write_bytes(b"x")
    proj = tmp_path / "p.openscreen"
    proj.write_text(json.dumps({"assets": [
        {"originalPath": "/r/rec.mp4", "cameraTrack": {"sourcePath": str(cam), "offsetMs": -1874}},
        {"originalPath": "/r/nocam.mp4"},
        {"originalPath": "/r/gone.mp4", "cameraTrack": {"sourcePath": "/nope.webm", "offsetMs": 0}}]}))
    assert sh.load_openscreen([proj]) == [("/r/rec.mp4", str(cam), 1.874)]


def test_cam_crop_centre_keeps_low_face_centred():
    box = (1100.0, 820.0, 260.0, 300.0)              # face sitting low in a 2560x1440 webcam
    cw, ch, x0, y0 = sh.cam_crop(box, 2560, 1440, 1.125, pad=3.4, centre=True)
    cy = 820 + 150 + 0.05 * 300
    assert abs((y0 + ch / 2) - cy) <= 2 and y0 + ch <= 1440   # centred on the face, inside the frame
    assert ch >= 2.0 * 300 - 2                                # never tighter than min_pad
    floor = sh.cam_crop((1100.0, 1050.0, 300.0, 360.0), 2560, 1440, 1.125, pad=3.4, centre=True)
    assert floor[1] >= 2.0 * 360 - 2                          # too low to centre: min_pad wins, clamped
    loose = sh.cam_crop(box, 2560, 1440, 1.125, pad=3.4)      # old behaviour: clamped at the bottom edge
    assert loose[1] > ch and loose[3] + loose[1] == 1440


def test_join_hyphens():
    ws = [{"w": "built", "s": 0, "e": 1}, {"w": "-in", "s": 1, "e": 2}, {"w": "-", "s": 2, "e": 3}, {"w": "plugin", "s": 3, "e": 4}]
    assert [(w["w"], w["e"]) for w in sh.join_hyphens(ws)] == [("built-in", 2), ("-", 3), ("plugin", 4)]
    ws = [{"w": w, "s": i, "e": i + 1} for i, w in enumerate(["$4", ",500,", "about", "70", "%"])]
    assert [w["w"] for w in sh.join_hyphens(ws)] == ["$4,500,", "about", "70%"]


def test_fix_vocab():
    ws = [{"w": w, "s": i, "e": i + 1} for i, w in enumerate(
        "connect your go -high level directly to Grockbot. HighLevel's level grok plugin".split())]
    out = sh.fix_vocab(sh.join_hyphens(ws), "GoHighLevel, HighLevel, GrokBot")
    assert [w["w"] for w in out] == ["connect", "your", "GoHighLevel", "directly", "to", "GrokBot.",
                                     "HighLevel's", "level", "grok", "plugin"]
    assert (out[2]["s"], out[2]["e"]) == (2, 5)
