#!/usr/bin/env python
"""Label real frames by hand in the browser, one key per class.

    python scripts/label_page.py            # then open http://127.0.0.1:8765

Keys 1-4 switch a class on or off, Enter saves and moves on, Backspace goes back.
Every frame is saved at once, so you can stop and continue later. The page never shows
what a model or the nuScenes annotations said, so your labels stay independent.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vsm.config import load_settings  # noqa: E402
from vsm.datasets import load_nuscenes_mini  # noqa: E402
from vsm.taxonomy import HAZARD_CLASSES, SCENARIO_TAXONOMY  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "hand_labels.jsonl"

PAGE = """<!doctype html><meta charset=utf-8><title>Label frames</title>
<style>
body{margin:0;background:#16181d;color:#e8e8ea;font:16px system-ui}
main{max-width:1200px;margin:auto;padding:12px}
img{width:100%;border-radius:6px}
button{font:inherit;padding:10px 14px;margin:4px;border:1px solid #555;border-radius:6px;
background:#262a32;color:inherit;cursor:pointer}
button.on{background:#e0a83a;color:#16181d}
small{display:block;color:#a9adb6;margin:3px 6px}
</style><main><p id=count></p><img id=frame alt="camera frame"><div id=keys></div>
<button id=save>Enter: save and next</button><button id=back>Backspace: go back</button>
<div id=help></div></main><script>
let state, at = 0, on = new Set();
const $ = id => document.getElementById(id);
function show() {
  const frame = state.frames[at];
  $('count').textContent = `Frame ${at + 1} of ${state.frames.length}, ` +
    `${Object.keys(state.labels).length} labelled. No key = nothing special in this frame.`;
  $('frame').src = 'image/' + at;
  on = new Set(state.labels[frame] || []);
  draw();
}
function draw() {
  $('keys').replaceChildren(...state.classes.map((name, i) => {
    const b = document.createElement('button');
    b.textContent = `${i + 1}: ${name.replaceAll('_', ' ')}`;
    b.className = on.has(name) ? 'on' : '';
    b.onclick = () => flip(name);
    return b;
  }));
}
function flip(name) { on.has(name) ? on.delete(name) : on.add(name); draw(); }
async function save() {
  const body = JSON.stringify({index: at, classes: [...on]});
  const reply = await fetch('label', {method: 'POST', body});
  if (!reply.ok) { $('count').textContent = 'Not saved: ' + await reply.text(); return; }
  state.labels[state.frames[at]] = [...on];
  if (at + 1 < state.frames.length) at++;
  show();
}
function back() { if (at) at--; show(); }
$('save').onclick = save; $('back').onclick = back;
onkeydown = e => {
  const name = state.classes[+e.key - 1];
  if (name) flip(name);
  else if (e.key === 'Enter') { e.preventDefault(); save(); }
  else if (e.key === 'Backspace') { e.preventDefault(); back(); }
};
fetch('state').then(r => r.json()).then(s => {
  state = s;
  at = Math.max(0, s.frames.findIndex(f => !(f in s.labels)));
  $('help').replaceChildren(...s.classes.map(c => {
    const line = document.createElement('small');
    line.textContent = c.replaceAll('_', ' ') + ': ' + s.definitions[c];
    return line;
  }));
  show();
});
</script>"""


def load_labels(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {r["frame_id"]: r["classes"] for r in records}


def make_handler(frames: list, out: Path) -> type[BaseHTTPRequestHandler]:
    labels = load_labels(out)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: bytes, kind: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self.reply(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/state":
                state = {
                    "frames": [f.frame_id for f in frames],
                    "labels": labels,
                    "classes": HAZARD_CLASSES,
                    "definitions": {c: SCENARIO_TAXONOMY[c]["definition"] for c in HAZARD_CLASSES},
                }
                self.reply(json.dumps(state).encode(), "application/json")
            elif self.path.startswith("/image/") and self.path[7:].isdigit():
                index = int(self.path[7:])
                if index < len(frames):
                    self.reply(frames[index].image_path.read_bytes(), "image/jpeg")
                else:
                    self.reply(b"no such frame", "text/plain", 404)
            else:
                self.reply(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            try:
                size = int(self.headers.get("Content-Length", 0))
                sent = json.loads(self.rfile.read(size))
                frame = frames[int(sent["index"])]
                classes = [c for c in HAZARD_CLASSES if c in sent["classes"]]
            except (ValueError, KeyError, IndexError, TypeError):
                self.reply(b"bad label", "text/plain", 400)
                return
            labels[frame.frame_id] = classes
            order = [f for f in frames if f.frame_id in labels]
            lines = [
                {"frame_id": f.frame_id, "scene_id": f.scene_id, "classes": labels[f.frame_id]}
                for f in order
            ]
            out.parent.mkdir(exist_ok=True)
            temporary = out.with_suffix(".tmp")
            temporary.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
            temporary.replace(out)
            self.reply(b"saved", "text/plain")

        def log_message(self, *args: object) -> None:
            pass

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=100, help="frames, spread over all scenes")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    frames = load_nuscenes_mini(load_settings().nuscenes_dir, max_frames=args.n)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(frames, OUT))
    print(f"{len(frames)} frames. Open http://127.0.0.1:{args.port} (Ctrl+C stops). Saves to {OUT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
