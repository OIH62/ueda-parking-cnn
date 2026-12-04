"""우에다 시청 주차장의 공식 JPEG를 받아 같은 출처의 웹앱에 전달한다."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import format_datetime, parsedate_to_datetime
from http.client import HTTPException
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import re
import sys
from threading import Lock
import time
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen
import webbrowser


ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))
CAMERA_URL = "https://live.ucv.co.jp/img/uedashi2.jpg"
SERVICE = b"ueda-parking-cnn/4"
REFRESH_SECONDS = 60
POLL_TOLERANCE_SECONDS = 2
MIN_RECHECK_SECONDS = 10
MAX_AGE_SECONDS = 5 * 60
MAX_BYTES = 8 * 1024 * 1024
HOME_PAGE = "/src/web/index.html"
STATIC_ALIASES = {
    "/": HOME_PAGE, "/index.html": HOME_PAGE,
    "/src/ueda.js": "/src/web/ueda.js", "/src/ueda.css": "/src/web/ueda.css",
}
HISTORY_OUTPUT = ROOT / "data/ueda-history/inference.json"
INFERENCE_FILES = (
    "data/ueda-layout.json", "model/ueda-yolox.onnx", "model/ueda-u95-mark.png", "model/ueda-floor-marks.png",
    "src/cnn/ueda_model.py", "src/cnn/marked_bays.py", "src/cnn/pavement.py",
    "src/cnn/archive_layout.py", "src/cnn/detector.py",
)


@dataclass(frozen=True)
class Frame:
    image: bytes
    source_time: datetime | None
    fetched_at: datetime
    frame_id: str

    # 사진의 주소와 촬영 시각을 정리한다.
    def metadata(self, record=None):
        data = {"frameId": self.frame_id, "sourceModified": self.source_time.isoformat() if self.source_time else None}
        if record is None:
            image_path = "/api/ueda.jpg"
            data.update(mode="live", fetchedAt=self.fetched_at.isoformat())
        else:
            image_path = f"/api/ueda/history/{record['id']}/image.jpg"
            data.update(mode="history", fetchedAt=record.get("capturedAt"))
            for field in ("sourceDate", "period", "timeLabel", "viewNote", "sourceUrl"):
                if field in record:
                    data[field] = record[field]
        data["imageUrl"] = image_path + "?frame=" + self.frame_id
        return data


class FeedError(Exception):
    pass


# 선택한 저장 사진과 해당 사진의 주차칸 배치를 읽는다.
def recorded_frame(record_id):
    folder = ROOT / "data/ueda-history"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    entry = next((r for r in manifest["frames"] if r["id"] == record_id), None)
    if entry is None:
        raise KeyError(record_id)
    path = (folder / entry["file"]).resolve()
    if path.parent != folder or path.suffix.lower() != ".jpg":
        raise ValueError("Invalid recorded frame path")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry["sha256"]:
        raise ValueError("Recorded frame checksum mismatch")
    capture = entry.get("sourceModified")
    source_time = None
    if capture:
        timestamp = datetime.fromisoformat(capture.replace("Z", "+00:00"))
        if timestamp.utcoffset() is None:
            raise ValueError("Archive timestamp must include its time zone")
        source_time = timestamp.astimezone(timezone.utc)
    frame = Frame(data, source_time, datetime.now(timezone.utc), digest)
    return frame, frame.metadata(entry), entry.get("view")


# 공식 카메라에서 최신 사진을 받아 촬영 시각을 확인한다.
def fetch_camera():
    request = Request(CAMERA_URL, headers={"Accept": "image/jpeg", "Cache-Control": "no-cache"})
    with urlopen(request, timeout=12) as response:
        if response.headers.get_content_type() != "image/jpeg":
            raise FeedError("카메라가 JPEG 사진을 보내지 않았습니다.")
        image = response.read(MAX_BYTES + 1)
        if len(image) > MAX_BYTES or not (image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9")):
            raise FeedError("카메라 사진이 불완전합니다.")
        try:
            source_time = parsedate_to_datetime(response.headers.get("Last-Modified", "")).astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FeedError("카메라 사진의 갱신 시각을 확인할 수 없습니다.") from exc
    now = datetime.now(timezone.utc)
    if not -60 <= (now - source_time).total_seconds() <= MAX_AGE_SECONDS:
        raise FeedError("카메라에서 최근 5분 이내의 사진을 확인할 수 없습니다.")
    return Frame(image, source_time, now, hashlib.sha256(image).hexdigest())


# 분석 파일의 변경 여부를 확인할 해시값을 구한다.
def inference_sources():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in INFERENCE_FILES}


# 사진과 분석 조건이 일치하면 저장해 둔 판정을 반환한다.
def recorded_prediction(frame, view, sources):
    try:
        payload = json.loads(HISTORY_OUTPUT.read_bytes())
        entry = payload["frames"].get(frame.frame_id)
        if not entry or entry["view"] != view or hashlib.sha256(frame.image).hexdigest() != frame.frame_id:
            return None
        if payload["sources"] != sources:
            return None
        result = entry["result"]
        encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")
        if hashlib.sha256(encoded).hexdigest() != entry["resultSha256"]:
            return None
        return {**result, "analysisSource": "precomputed"}
    except (OSError, TypeError, AttributeError, KeyError, ValueError):
        return None


class CameraCache:
    # 사진과 분석 결과를 보관할 공간을 준비한다.
    def __init__(self):
        self.lock = Lock()
        self.next_attempt = 0.0
        self.frame = None
        self.error = None
        self.history = OrderedDict()
        self.model_lock = Lock()
        self.cache_lock = Lock()
        self.results = OrderedDict()
        self.recorded_results = OrderedDict()

    # 사진 ID로 이전에 받아 둔 원본을 찾는다.
    def pinned(self, frame_id):
        with self.cache_lock:
            return self.history.get(frame_id)

    # 사진의 주차칸을 판정하고 요청에 따라 보류 칸을 다시 검사한다.
    def prediction(self, frame, recorded=False, view=None, force=False, review=False):
        sources = inference_sources() if recorded else None
        if recorded and not force:
            prepared = recorded_prediction(frame, view, sources)
            if prepared is not None:
                return prepared
        layout_path = ROOT / "data/ueda-layout.json"
        layout_bytes = layout_path.read_bytes()
        layout_hash = hashlib.sha256(layout_bytes).hexdigest()
        key = (frame.frame_id, layout_hash, json.dumps(view, sort_keys=True, separators=(",", ":")),
               tuple(sources.values()) if sources else None)
        cache = self.recorded_results if recorded else self.results
        with self.cache_lock:
            result = cache.get(key)
        if not force and result is not None and (not review or "review" in result):
            return {**result, "analysisSource": "reviewed" if "review" in result else "memory"}
        with self.model_lock:
            if layout_path.read_bytes() != layout_bytes:
                raise RuntimeError("Parking layout changed while waiting; retry this frame")
            with self.cache_lock:
                result = cache.get(key)
            source = "memory"
            if result is None or force:
                from src.cnn.ueda_model import analyze
                result = analyze(frame.image, view=view) if view is not None else analyze(frame.image)
                if layout_path.read_bytes() != layout_bytes:
                    raise RuntimeError("Parking layout changed during inference; retry this frame")
                result = {**result, "layoutSha256": layout_hash}
                with self.cache_lock:
                    cache[key] = result
                    if len(cache) > (3 if recorded else 4):
                        cache.popitem(last=False)
                source = "computed"
            if review and "review" not in result:
                from src.cnn.review_bays import review_unknown
                result = review_unknown(frame.image, deepcopy(result))
                if layout_path.read_bytes() != layout_bytes:
                    raise RuntimeError("Parking layout changed during review; retry this frame")
                with self.cache_lock:
                    cache[key] = result
            if "review" in result:
                source = "reviewed"
            return {**result, "analysisSource": source}

    # 최근 사진을 반환하고 갱신 시각이 되면 새 사진을 받는다.
    def current(self):
        with self.lock:
            started = time.monotonic()
            if started >= self.next_attempt:
                try:
                    self.frame = fetch_camera()
                    with self.cache_lock:
                        self.history[self.frame.frame_id] = self.frame
                        self.history.move_to_end(self.frame.frame_id)
                        if len(self.history) > 4:
                            self.history.popitem(last=False)
                    self.error = None
                except (URLError, OSError, HTTPException, FeedError) as exc:
                    self.error = str(exc) if isinstance(exc, FeedError) else "카메라에 연결할 수 없습니다."
                finished = time.monotonic()
                if self.error:
                    self.next_attempt = finished + 15
                else:
                    interval = REFRESH_SECONDS - POLL_TOLERANCE_SECONDS
                    age = max(0, (self.frame.fetched_at - self.frame.source_time).total_seconds())
                    self.next_attempt = max(finished + MIN_RECHECK_SECONDS,
                                            min(started + interval, finished + interval - age))
            if self.error:
                raise FeedError(self.error)
            if (datetime.now(timezone.utc) - self.frame.source_time).total_seconds() > MAX_AGE_SECONDS:
                raise FeedError("카메라의 최근 사진을 기다리고 있습니다.")
            return self.frame


class AppHandler(SimpleHTTPRequestHandler):
    # 프로젝트 폴더를 웹 파일의 기준 경로로 지정한다.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    # 폴더 목록 요청에 404 오류를 보낸다.
    def list_directory(self, path):
        self.send_error(404)

    # 상태 코드와 데이터를 HTTP 응답으로 보낸다.
    def response(self, status, mime, body, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in headers:
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    # 결과를 JSON 형식으로 보낸다.
    def json_response(self, status, obj, headers=()):
        self.response(status, "application/json; charset=utf-8",
                      json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8"), headers)

    # 요청 주소에 맞춰 사진, 분석 결과 또는 웹 파일을 보낸다.
    def dispatch(self):
        host = self.headers.get("Host", "").partition(":")[0].lower()
        if host not in ("localhost", "127.0.0.1"):
            self.send_error(403)
            return
        address = urlsplit(self.path)
        path = address.path
        review = path == "/api/ueda/review"
        if review and self.command != "POST":
            self.json_response(405, {"error": "보류 칸 재분석은 POST로 요청해 주세요."}, [("Allow", "POST")])
            return
        if self.command == "POST" and not review:
            self.json_response(405, {"error": "이 경로는 POST를 지원하지 않습니다."}, [("Allow", "GET, HEAD")])
            return
        if path == "/api/health":
            self.response(200, "text/plain", SERVICE)
        elif review or path in ("/api/ueda.jpg", "/api/ueda/result") or path.startswith("/api/ueda/history/"):
            query = parse_qs(address.query, keep_blank_values=True)
            view = None
            pinned_live = path in ("/api/ueda.jpg", "/api/ueda/result") and "frame" in query
            if review or pinned_live:
                ids = query.get("frame", [])
                if len(ids) != 1 or not re.fullmatch(r"[0-9a-f]{64}", ids[0]):
                    self.json_response(400, {"error": "실시간 사진의 식별자가 올바르지 않습니다."})
                    return
                frame = self.server.camera.pinned(ids[0])
                if frame is None:
                    self.json_response(410, {"error": "이 사진은 서버에서 만료됐습니다. 최신 사진을 받아 주세요."})
                    return
                metadata = frame.metadata()
            elif path.startswith("/api/ueda/history/"):
                segments = path.split("/")
                if len(segments) != 6 or segments[5] not in ("result", "image.jpg"):
                    self.send_error(404)
                    return
                try:
                    frame, metadata, view = recorded_frame(segments[4])
                except KeyError:
                    self.json_response(404, {"error": "목록에 없는 사진입니다."})
                    return
                except (OSError, ValueError) as exc:
                    self.log_error("Recorded frame error: %s", exc)
                    self.json_response(503, {"error": "저장한 원본 사진을 확인할 수 없습니다. 프로젝트 파일을 확인해 주세요."})
                    return
                if path.endswith(".jpg") and "frame" in query and query["frame"][0] != frame.frame_id:
                    self.json_response(410, {"error": "저장 사진이 교체됐습니다. 사진을 다시 선택해 주세요."})
                    return
            else:
                try:
                    frame = self.server.camera.current()
                except FeedError as exc:
                    self.json_response(503, {"error": str(exc)}, [("Retry-After", "15")])
                    return
                metadata = frame.metadata()
            if review or path.endswith("/result"):
                try:
                    recorded = metadata["mode"] == "history"
                    result = self.server.camera.prediction(
                        frame, recorded=recorded, view=view,
                        force=recorded and query.get("force") == ["1"], review=review)
                except Exception as exc:
                    self.log_error("CNN error: %s", exc)
                    if isinstance(exc, ImportError):
                        error = "CNN 실행 환경을 불러올 수 없습니다. 프로젝트 폴더에서 python -m pip install -r requirements.txt 를 실행해 주세요."
                    elif isinstance(exc, FileNotFoundError):
                        error = "CNN에 필요한 모델 또는 주차 구역 파일이 없습니다. 프로젝트 압축을 모두 풀었는지 확인해 주세요."
                    else:
                        error = "이번 사진을 CNN으로 분석하지 못했습니다. 서버 창에서 오류 내용을 확인할 수 있습니다."
                    self.json_response(503, {"error": error, **metadata})
                    return
                self.json_response(200, {**result, **metadata})
                return
            headers = [("X-Frame-Id", frame.frame_id)]
            if frame.source_time:
                source_time = format_datetime(frame.source_time, usegmt=True)
                headers.extend([("Last-Modified", source_time), ("X-Source-Last-Modified", source_time)])
            if metadata["fetchedAt"]:
                headers.append(("X-Fetched-At", metadata["fetchedAt"]))
            self.response(200, "image/jpeg", frame.image, headers)
        elif path.startswith("/api/"):
            self.send_error(404)
        else:
            self.path = STATIC_ALIASES.get(path, self.path)
            static_path = Path(self.translate_path(self.path)).resolve()
            if not static_path.is_relative_to(ROOT) or not static_path.is_file():
                self.send_error(404)
                return
            if self.command == "HEAD":
                super().do_HEAD()
            else:
                super().do_GET()

    do_GET = do_HEAD = do_POST = dispatch


# 같은 주소에서 주차장 서버가 실행 중인지 확인한다.
def is_existing_app(base_url):
    try:
        with urlopen(base_url + "/api/health", timeout=2) as response:
            return response.read(len(SERVICE) + 1) == SERVICE
    except (URLError, OSError):
        return False


# 로컬 서버를 시작하고 실행 옵션에 따라 브라우저를 연다.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="기본 브라우저에서 앱 열기")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    base = f"http://127.0.0.1:{args.port}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), AppHandler)
    except OSError:
        if args.open and is_existing_app(base):
            webbrowser.open(base)
            return
        raise SystemExit(f"Could not bind {base}. Select another port with --port.")
    server.camera = CameraCache()
    base = f"http://127.0.0.1:{server.server_port}"
    with server:
        print(f"Ueda Parking CNN: {base}/  (Ctrl+C to stop)", flush=True)
        if args.open:
            webbrowser.open(base)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
