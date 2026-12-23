"""API tests with a stand-in for core.py, so they run in seconds without torch or a model download.

    pip install fastapi python-multipart httpx numpy soundfile pytest
    pytest tests
"""
import importlib, io, os, sys, tempfile, threading, types
import numpy as np, pytest, soundfile as sf
from fastapi.testclient import TestClient

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app")

def wav(seconds=1.0, sr=16000):
    b = io.BytesIO(); sf.write(b, np.zeros(int(sr * seconds), "float32"), sr, format="WAV"); return b.getvalue()

def fake_core():
    c = types.ModuleType("core")
    c._load = lambda: {"shared": False}
    c.transcribe = lambda clip, which="mine", adapter=None: adapter["id"] if adapter else which
    c.word_error_rate = lambda ref, hyp: 0.0
    c.train_personal = lambda clips, texts, progress=None: {"id": "same", "train_seconds": 1, "n_clips": len(clips)}
    def save(ad, path):
        with open(path, "wb") as f: f.write(b"voice")
    def load(path):
        with open(path, "rb") as f:
            if f.read() != b"voice": raise ValueError("bad file")
        return {"id": "same", "n_clips": 10}
    c.save_adapter, c.load_adapter = save, load
    return c

@pytest.fixture
def make(monkeypatch, tmp_path):
    """make(debug=...) -> (client, server module), with all temp files going to tmp_path."""
    def _make(debug=False):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        monkeypatch.setenv("MYVOICE_DEBUG_AUDIO", "1" if debug else "0")
        monkeypatch.syspath_prepend(APP)
        monkeypatch.setitem(sys.modules, "core", fake_core())
        monkeypatch.delitem(sys.modules, "server", raising=False)
        server = importlib.import_module("server")
        return TestClient(server.app), server
    return _make

def say(client, **data): return client.post("/api/transcribe", files={"audio": wav()}, data=data)

def test_recordings_are_not_kept_or_served(make, tmp_path):
    client, _ = make()
    assert say(client).status_code == 200
    assert client.get("/api/last.wav").status_code == 404
    assert list(tmp_path.iterdir()) == []

def test_debug_audio_is_opt_in(make):
    client, _ = make(debug=True)
    say(client)
    assert client.get("/api/last.wav").content == wav()

def test_slow_transcription_does_not_block_other_requests(make):
    client, server = make()
    started, release = threading.Event(), threading.Event()
    def slow(clip, which="mine", adapter=None):
        started.set(); assert release.wait(10); return which
    server.core.transcribe = slow
    got = {}
    with client:  # one event loop for every request, like the real server
        t = threading.Thread(target=lambda: got.update(slow=say(client).status_code)); t.start()
        assert started.wait(5)
        poll = threading.Thread(target=lambda: got.update(poll=client.get("/api/train/nope").status_code)); poll.start()
        poll.join(3); answered = "poll" in got
        release.set(); t.join(); poll.join()
    assert answered and got == {"poll": 404, "slow": 200}

def test_unknown_voice_is_an_error_not_the_shared_model(make):
    client, _ = make()
    assert say(client, voice="v-gone").status_code == 404
    assert say(client).json()["myvoice"] == "mine"

def test_voice_download_and_upload_leave_no_files(make, tmp_path):
    client, _ = make()
    first = client.post("/api/voice", files={"file": b"voice"}).json()["voice"]
    got = client.get(f"/api/voice/{first}")
    assert got.content == b"voice" and "my-voice.safetensors" in got.headers["content-disposition"]
    assert client.post("/api/voice", files={"file": b"junk"}).status_code == 400
    assert list(tmp_path.iterdir()) == []

def test_voices_whose_files_share_an_id_stay_separate(make):
    client, _ = make()
    a, b = (client.post("/api/voice", files={"file": b"voice"}).json()["voice"] for _ in range(2))
    assert a != b
    assert [say(client, voice=v).json()["myvoice"] for v in (a, b)] == [a, b]

@pytest.mark.parametrize("indices", ["a,b", "0,1", ",".join(["99"] * 10)])
def test_bad_training_requests_get_400(make, indices):
    client, _ = make()
    r = client.post("/api/train", files=[("files", wav())] * 10, data={"indices": indices})
    assert r.status_code == 400
