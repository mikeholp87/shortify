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
