"""The hand-labelling page, driven over HTTP as the browser does."""

from __future__ import annotations

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from vsm.config import REPO_ROOT
from vsm.datasets import load_synthetic

spec = importlib.util.spec_from_file_location("label_page", REPO_ROOT / "scripts/label_page.py")
label_page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(label_page)


@pytest.fixture
def site(tmp_path: Path):
    frames = load_synthetic(n=3, out_dir=tmp_path / "frames")
    out = tmp_path / "results" / "hand.jsonl"
    server = ThreadingHTTPServer(("127.0.0.1", 0), label_page.make_handler(frames, out))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", frames, out
    server.shutdown()
    server.server_close()


def post(url: str, body: dict) -> int:
    request = urllib.request.Request(url + "/label", data=json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(request) as reply:
        return reply.status


def test_labels_are_saved_and_can_be_changed(site) -> None:
    url, frames, out = site
    assert post(url, {"index": 1, "classes": ["road_change", "made_up"]}) == 200
    assert post(url, {"index": 0, "classes": []}) == 200
    assert post(url, {"index": 1, "classes": ["construction_zone"]}) == 200
    assert label_page.load_labels(out) == {
        frames[0].frame_id: [],
        frames[1].frame_id: ["construction_zone"],
    }


def test_page_state_and_images(site) -> None:
    url, frames, _ = site
    assert b"Label frames" in urllib.request.urlopen(url).read()
    assert len(json.load(urllib.request.urlopen(url + "/state"))["frames"]) == 3
    image = urllib.request.urlopen(url + "/image/2").read()
    assert image == frames[2].image_path.read_bytes()


@pytest.mark.parametrize("path", ["/image/99", "/image/../x", "/nope"])
def test_unknown_paths_are_404(site, path: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(site[0] + path)
    assert error.value.code == 404


def test_bad_labels_are_refused(site) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        post(site[0], {"index": 99, "classes": []})
    assert error.value.code == 400
    assert not site[2].exists()
