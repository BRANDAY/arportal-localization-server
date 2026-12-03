"""FastAPI server. Start with ``uv run locserver-serve`` (see README)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import shutil
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

from . import API_VERSION, SERVICE_ID, __version__, bridge, config, instancelock, netinfo, roommodel, wifihint
from . import geometry as g
from .archive import Archive
from .capture import Frame, VideoCapture, rotate_image_cw, rotate_intrinsics_cw, sharpness
from .features import EXTRACTOR_NAME, MATCHER_NAME, FeaturePipeline
from .gate import Gate, frames_for
from .jobs import JobManager
from .localize import DeviceCalibrationStore, LocalizeOptions, Localizer
from .mapstore import LocMap, check_id, list_map_dirs, load_map, utc_now
from .monitor import MAX_BATCH_BYTES, BatchTooLarge, LoopWatchdog, Monitor, usage_flow
from .responses import (
    AlignOptions,
    Observation,
    anchor_pose_dict,
    compute_alignment,
    door_stability,
    localization_dict,
    mat,
    parse_ar_pose,
    resolve_portal,
    strip_private,
)
from .roomplan import empty_room, opening_by_id

log = logging.getLogger("locserver.server")

MAX_IMAGE_BYTES = 25 * 2**20
MAX_VIDEO_BYTES = 150 * 2**20
SESSION_TTL_S = 30 * 60
SESSION_MAX_OBS = 60
MAX_MESH_BYTES = 200 * 2**20
CAPABILITIES = ["recording_upload", "jobs", "room_plan", "auto_portal", "device_log", "monitor_ui", "staff_door", "door_size", "rooms_admin", "service_bridge", "wifi_hint", "several_phones", "room_model", "scan_quality"]
UI_FILE = Path(__file__).parent / "ui" / "index.html"
UNTRACKED_PREFIXES = ("/ui", "/monitor", "/favicon", "/docs", "/openapi")  # the panel itself is not a device
API_REVISION = 7
MAX_ROOMS_TRIED = 6  # rooms one /localize request may try when it has to find the room itself


class State:
    def __init__(self, maps_dir: Path, device: str = "auto", max_keypoints: int = 2048, pipe=None, localizer=None,
                 calibration_dir: Path | None = None, server_name: str | None = None, work_dir: Path | None = None,
                 job_runner=None, keep_incoming: Path | None = None):
        """``pipe`` / ``localizer`` / ``job_runner`` can be injected (the API tests use stubs without models)."""
        self.maps_dir = Path(maps_dir)
        self.work_dir = Path(work_dir or config.work_dir())
        self.server_name = server_name or config.server_name()
        self.pipe = pipe or FeaturePipeline(device, max_keypoints=max_keypoints)
        self.loc_opts = LocalizeOptions()
        self.align_opts = AlignOptions()
        self.calib = DeviceCalibrationStore(calibration_dir or config.calibration_dir())
        self.localizer = localizer or Localizer(self.pipe, self.calib, self.loc_opts)
        self.maps: dict[str, LocMap] = {}
        self.sessions: dict[str, dict] = {}
        self.gpu_lock = Gate()  # one inference at a time (4 GB VRAM), first come first served
        self.started = time.time()
        self.reload()
        self.jobs = JobManager(self.maps_dir, self.work_dir, self.reload_one, device, job_runner)
        self.archive = Archive(keep_incoming)
        self.jobs.keep_inputs = self.archive.enabled
        self.monitor = Monitor(self.work_dir)
        self.watchdog = LoopWatchdog(self.work_dir)
        self._points_cache: dict = {}
        self._addr_cache: tuple = (0.0, [])
        self._warm_up()

    def _warm_up(self) -> None:
        """Run both networks once so that the first real request is not 1-2 s slower."""
        if not hasattr(self.pipe, "extract"):
            return
        try:
            rng = np.random.default_rng(0)
            img = cv2.resize(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
            f = self.pipe.extract(img)
            self.pipe.match(f, f)
            self.pipe.sync()
        except Exception as e:  # never block start-up on this
            log.warning("warm-up failed: %s", e)
        # ... and one whole localisation of a picture of a room against that room: the first request of a phone took
        # 21 s on a freshly started server (the networks at the real picture size, the matcher at real numbers of
        # points and the pose solver all start slowly once); with this it is the first phone's 1.5 s like any other.
        try:
            for m in self.maps.values():
                if not m.images or not hasattr(self.localizer, "localize"):
                    continue
                img = cv2.imread(str(m.path / "images" / m.images[len(m.images) // 2].name), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                t = time.perf_counter()
                self.localizer.localize(m, img, None, None, True)
                self.pipe.sync()
                log.info("warm-up: one localisation in room %s took %.1f s", m.map_id, time.perf_counter() - t)
                break
        except Exception as e:
            log.warning("warm-up localisation failed: %s", e)

    def reload(self) -> list[str]:
        maps = {}
        for d in list_map_dirs(self.maps_dir):
            try:
                m = load_map(d)
                maps[m.map_id] = m
            except Exception as e:
                log.error("cannot load map %s: %s", d, e)
        self.maps = maps
        return sorted(maps)

    def reload_one(self, map_id: str) -> None:
        """(Re)load one map from disk - called when a background job has finished it."""
        self.maps = {**self.maps, map_id: load_map(self.maps_dir / map_id)}
        for k in [k for k, s in self.sessions.items() if s["map_id"] == map_id]:
            del self.sessions[k]  # observations of the replaced map are meaningless now

    def get_map(self, map_id: str | None) -> LocMap:
        if not map_id:
            if len(self.maps) == 1:
                return next(iter(self.maps.values()))
            raise HTTPException(422, f"map_id is required (loaded maps: {sorted(self.maps)})")
        if map_id not in self.maps:
            raise HTTPException(404, f"unknown map {map_id!r} (loaded maps: {sorted(self.maps)})")
        return self.maps[map_id]

    def session(self, session_id: str, map_id: str) -> dict:
        now = time.time()
        for k in [k for k, s in self.sessions.items() if now - s["used"] > SESSION_TTL_S]:
            del self.sessions[k]
        s = self.sessions.get(session_id)
        if s is None or s["map_id"] != map_id:
            s = self.sessions[session_id] = {"map_id": map_id, "observations": [], "door_track": [], "created": now}
        s["used"] = now
        return s


def _floats(text: str | None, n: int, name: str) -> list[float] | None:
    if text is None or text == "":
        return None
    try:
        v = json.loads(text) if text.strip().startswith("[") else [float(x) for x in text.replace(";", ",").split(",")]
        v = [float(x) for x in v]
    except (ValueError, TypeError):
        raise HTTPException(422, f"{name}: expected {n} numbers")
    if len(v) != n:
        raise HTTPException(422, f"{name}: expected {n} numbers, got {len(v)}")
    return v


def _sim3_from_matrix(M) -> g.Sim3:
    M = np.asarray(M, dtype=float)
    if M.shape != (4, 4):
        raise ValueError("T_arworld_from_map must be 4x4")
    s = float(np.cbrt(np.linalg.det(M[:3, :3])))
    if not np.isfinite(s) or s <= 0:
        raise ValueError("T_arworld_from_map is not a similarity transform")
    return g.Sim3(s, g.project_to_rotation(M[:3, :3] / s), M[:3, 3])


def _anchor_json(lmap: LocMap, name: str) -> dict:
    a = lmap.anchors().get(name)
    if a is None:
        raise HTTPException(404, f"map {lmap.map_id!r} has no anchor {name!r}")
    return {"map_id": lmap.map_id, "name": name, "frame": "map", **a}


def _frame_id(m: LocMap) -> str | None:
    """Names the room's frame: it changes when the room is scanned again (door and bridge belong to one frame)."""
    return m.meta.get("created_utc")


def _vps_place(v: dict) -> tuple[str, str]:
    loc = v.get("location_id")
    if not isinstance(loc, str) or not 0 < len(loc.strip()) <= 128:
        raise ValueError("vps.location_id: a text of 1 to 128 characters")
    return str(v.get("provider") or "reactvision")[:40], loc.strip()


def _check_vps(v, old: dict | None, frame_id, device: str | None) -> dict | None:
    """The room's place at an external positioning service and the bridge from that service's map to the room."""
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("vps: an object or null")
    if "door" in v:
        raise ValueError("vps.door is gone: a room has one door (PUT /maps/{id}/anchors/portal). Send vps.bridge - "
                         "how the service's map lies in the room's frame - or POST /maps/{id}/vps/bridge")
    unknown = set(v) - {"provider", "location_id", "bridge", "note"}
    if unknown:
        raise ValueError(f"vps: unknown field(s) {sorted(unknown)}")
    provider, loc = _vps_place(v)
    out: dict = {"provider": provider, "location_id": loc, "bridge": None}
    same_place = bool(old) and (old.get("provider"), old.get("location_id")) == (provider, loc)
    if v.get("bridge") is not None:
        out["bridge"] = bridge.from_client(v["bridge"], frame_id, device, utc_now())
    elif "bridge" not in v and same_place:  # a new note does not throw the measured bridge away
        out["bridge"] = old.get("bridge")
        if old.get("bridge_dropped"):
            out["bridge_dropped"] = old["bridge_dropped"]
    if v.get("note") is not None:
        out["note"] = str(v["note"])[:200]
    out["updated_utc"] = utc_now()
    return out


def _device_of(request: Request) -> str | None:
    """The id of the device that sent the request (header X-Device-Id), if it sent a valid one."""
    try:
        return check_id((request.headers.get("x-device-id") or "").strip(), "device id")
    except ValueError:
        return None


def _door_size(value, what: str) -> float:
    x = float(value)
    if not 0.3 <= x <= 6.0:
        raise ValueError(f"{what} must be between 0.3 and 6 metres")
    return x


def _map_extras(m: LocMap) -> dict:
    room = m.room()
    portal = resolve_portal(m)
    return {
        "label": m.meta.get("label"),
        "gravity_aligned": bool(m.meta.get("up")) or bool(room and room.get("status") != "unavailable"),
        "room_status": room.get("status", "unavailable") if room else "unavailable",
        "portal_source": portal["source"],
        "portal_confirmed": portal["confirmed"],
        "portal_size": [portal["width"], portal["height"]] if portal["width"] and portal["height"] else None,
        "frame_id": _frame_id(m),
        "vps": (vps := bridge.public_vps(m.meta.get("vps"), _frame_id(m))),
        "recognition": ["self-hosted"] + ([vps["provider"]] if vps and vps["bridge"] and vps["bridge"]["valid"] else []),
        "wifi": wifihint.public(m.meta.get("wifi")),  # how many networks are known for the room - never which
        "model": _model_row(m),
        "scan": _scan_row(m),
    }


def _model_row(m: LocMap) -> dict:
    """Is there a 3D model of the room (``GET /maps/{id}/model``), and how large."""
    info = roommodel.load_info(m.path)
    if not info:
        return {"available": False}
    return {"available": True, **{k: info.get(k) for k in ("vertices", "triangles", "area_m2", "bytes", "created_utc")}}


def _scan_row(m: LocMap) -> dict | None:
    """The verdict on the scan in short; all numbers are ``scan_quality`` of ``GET /maps/{id}``."""
    q = m.meta.get("scan_quality")
    if not q:
        return None
    return {"verdict": q.get("verdict"), "summary": q.get("summary"), "issues": [i.get("code") for i in q.get("issues") or []]}


def _wifi_seen(raw) -> dict:
    """The networks a phone sent (JSON text or parsed), as ``{bssid: rssi}``. Raises ``ValueError``."""
    if isinstance(raw, (str, bytes)):
        raw = json.loads(raw)
    return wifihint.parse(raw)


def _save_upload(upload: UploadFile, path: Path, limit: int, what: str) -> int:
    """Stream an upload to disk, refusing more than ``limit`` bytes."""
    n = 0
    with open(path, "wb") as fh:
        while chunk := upload.file.read(2**20):
            n += len(chunk)
            if n > limit:
                raise HTTPException(413, f"{what} is larger than the limit of {limit // 2**20} MB")
            fh.write(chunk)
    return n


def _mesh_name(upload: UploadFile, mesh_format: str | None) -> str:
    ext = (mesh_format or Path(upload.filename or "").suffix.lstrip(".") or "bin").lower()
    if not ext.isalnum() or len(ext) > 8:
        ext = "bin"
    return f"mesh.{ext}"


def pick_clip_frames(frames: list[Frame], n: int) -> list[Frame]:
    """The sharpest frame of each of ``n`` equal parts of a clip."""
    if len(frames) <= n:
        return frames
    out = []
    for part in np.array_split(np.arange(len(frames)), n):
        out.append(frames[int(max(part, key=lambda i: sharpness(frames[i].image)))])
    return out


def _rank(r) -> tuple:
    """Order of localisation results: a good one beats a weak one whatever the inlier counts, a weak one beats a failed one."""
    return (bool(r.success), r.quality == "good", r.num_inliers)


def create_app(state: State | None = None, maps_dir: Path | None = None, device: str = "auto",
               server_name: str | None = None) -> FastAPI:
    st = state or State(maps_dir or config.maps_dir(), device, server_name=server_name, keep_incoming=config.keep_incoming_dir())

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        """While the server runs, a watchdog notes every moment in which it stopped answering."""
        st.watchdog.start()
        heart = asyncio.create_task(st.watchdog.heart())
        try:
            yield
        finally:
            st.watchdog.stop()
            heart.cancel()

    app = FastAPI(title="locserver", version=__version__, description="Markerless visual localisation for an AR portal",
                  lifespan=lifespan)
    app.state.locserver = st

    # ---------------------------------------------- devices + monitoring --- #
    @app.middleware("http")
    async def track_requests(request: Request, call_next):
        """Book every request on the device that sent it (headers of docs/api-v2.md 9.1)."""
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            path = request.url.path
            if not path.startswith(UNTRACKED_PREFIXES):
                h = request.headers
                quiet = status < 400 and (path == "/health" or path.endswith("/log") or (request.method == "GET" and path.startswith("/jobs/")))
                if st.archive.enabled and not quiet:
                    st.archive.request_line({
                        "t": utc_now(), "method": request.method, "path": path, "status": status,
                        "ms": round((time.perf_counter() - t0) * 1000, 1), "device": h.get("x-device-id"),
                        "session": h.get("x-session-id"), "role": h.get("x-device-role"), "app": h.get("x-app-version"),
                        "error": getattr(request.state, "error_detail", None)})
                st.monitor.touch(h.get("x-device-id"), request.client.host if request.client else None, request.method, path, status,
                                 (time.perf_counter() - t0) * 1000, h.get("x-device-name"), h.get("x-session-id"), h.get("x-app-version"),
                                 h.get("x-device-role"))

    @app.exception_handler(HTTPException)
    async def remember_refusal(request: Request, exc: HTTPException):
        """The usual answer; the reason is also noted for requests.jsonl of the archive."""
        request.state.error_detail = exc.detail
        return await http_exception_handler(request, exc)

    @app.exception_handler(RequestValidationError)
    async def remember_bad_request(request: Request, exc: RequestValidationError):
        request.state.error_detail = str(exc.errors())[:600]
        return await request_validation_exception_handler(request, exc)

    @app.post("/devices/{device_id}/log")
    async def device_log_post(device_id: str, request: Request):
        """A batch of log events from the app (docs/api-v2.md 9.2)."""
        if int(request.headers.get("content-length") or 0) > MAX_BATCH_BYTES:
            raise HTTPException(413, f"a log batch must be smaller than {MAX_BATCH_BYTES // 1024} kB")
        raw = await request.body()
        if len(raw) > MAX_BATCH_BYTES:
            raise HTTPException(413, f"a log batch must be smaller than {MAX_BATCH_BYTES // 1024} kB")
        try:
            # in a worker thread: it appends to a file, and no disk write may run on the event loop
            return await run_in_threadpool(st.monitor.ingest, device_id, json.loads(raw), request.client.host if request.client else None)
        except BatchTooLarge as e:
            raise HTTPException(413, str(e))
        except (ValueError, TypeError) as e:
            raise HTTPException(422, f"bad log batch: {e}")

    @app.get("/devices")
    async def devices_list():
        return {"devices": st.monitor.list_devices()}

    @app.get("/devices/{device_id}/log")
    async def device_log_get(device_id: str, after: int = 0, limit: int = 500):
        if device_id not in st.monitor.devices:
            raise HTTPException(404, "unknown device")
        return st.monitor.device_log(device_id, after, limit)

    @app.delete("/devices/{device_id}")
    async def device_forget(device_id: str):
        if not st.monitor.forget(device_id):
            raise HTTPException(404, "unknown device")
        return {"deleted": device_id}

    @app.get("/ui", response_class=HTMLResponse)
    async def ui():
        """The monitoring panel: one self-contained page, nothing loaded from the internet."""
        try:
            return HTMLResponse(UI_FILE.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})
        except OSError:
            raise HTTPException(500, f"the panel file is missing: {UI_FILE}")

    def _addresses() -> list[str]:
        t, addrs = st._addr_cache
        if time.time() - t > 30:
            addrs = netinfo.lan_ipv4_addresses()
            st._addr_cache = (time.time(), addrs)
        return addrs

    @app.get("/monitor/state")
    def monitor_state(request: Request, device: str | None = None):
        """Everything the panel shows, in one answer (internal: may change without notice)."""
        import os
        import platform

        port = request.url.port or config.port()
        maps_ = [{**m.summary(), **_map_extras(m)} for m in st.maps.values()]
        jobs_ = st.jobs.list()[:8]
        devices_ = st.monitor.list_devices()
        return {
            "server": {
                "name": st.server_name, "version": __version__, "api_version": API_VERSION, "api_revision": API_REVISION,
                "capabilities": CAPABILITIES, "device": st.pipe.device, "device_name": st.pipe.device_name,
                "vram_mb": st.pipe.vram_mb(), "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
                "os": f"{platform.system()} {platform.release()}", "uptime_s": round(time.time() - st.started, 1),
                "urls": [f"http://{a}:{port}" for a in _addresses()], "port": port, "sessions": len(st.sessions),
                "models": {"extractor": EXTRACTOR_NAME, "matcher": MATCHER_NAME},
                "stalls": st.watchdog.public(), "localize": st.gpu_lock.status(),
            },
            "devices": devices_, "maps": maps_, "jobs": jobs_,
            "localizations": st.monitor.recent_localizations(30),
            "flow": usage_flow(devices_, maps_, jobs_, st.monitor, device),
            "last_id": st.monitor.feed_after(10**18)["last_id"], "server_time_ms": int(time.time() * 1000),
        }

    @app.post("/monitor/forget/{device_id}")
    async def monitor_forget(device_id: str):
        """The panel's "Forget" button (not booked as a request of the panel's own address)."""
        return {"deleted": device_id if st.monitor.forget(device_id) else None}

    @app.get("/monitor/feed")
    async def monitor_feed(after: int = 0, limit: int = 500):
        return st.monitor.feed_after(after, limit)

    @app.get("/monitor/map/{map_id}")
    def monitor_map(map_id: str, max_points: int = 6000):
        """Room plan, portal, a thinned point cloud and the camera path of one map (map coordinates)."""
        from .roomstage import map_up

        m = st.get_map(map_id)
        key = (m.map_id, m.meta.get("created_utc"), max_points)
        if key not in st._points_cache:
            ids = np.concatenate([im.point3D_ids for im in m.images])
            xyz = np.concatenate([im.xyz for im in m.images])
            _, first = np.unique(ids, return_index=True)
            first = first[(ids[first] >= 0) & np.isfinite(xyz[first]).all(1)]
            pts = xyz[first]
            if len(pts) > max_points:
                pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
            st._points_cache = {key: (np.round(pts.astype(float), 3).tolist(),
                                      np.round(np.array([im.center for im in m.images]), 3).tolist())}
        points, cameras = st._points_cache[key]
        room = m.room()
        up = (room or {}).get("up") or (map_up(m).tolist() if map_up(m) is not None else [0.0, 1.0, 0.0])
        return {"map_id": m.map_id, "up": up, "metric": m.metric, "room": room or empty_room("not computed"),
                "portal": strip_private(resolve_portal(m)), "points": points, "cameras": cameras,
                "last_localization": st.monitor.last_localization(m.map_id, success_only=True)}

    # ------------------------------------------------------------- info --- #
    @app.get("/health")
    async def health():
        """Identity and status. Answers from the event loop without touching the models,
        so it stays fast during a localisation and can be found by a subnet scan."""
        return {
            "status": "ok",
            "service": SERVICE_ID,
            "api_version": API_VERSION,
            "server_version": __version__,
            "server_name": st.server_name,
            "version": __version__,
            "device": st.pipe.device,
            "device_name": st.pipe.device_name,
            "vram_mb": st.pipe.vram_mb(),
            "models": {"extractor": EXTRACTOR_NAME, "matcher": MATCHER_NAME, "max_keypoints": st.pipe.max_keypoints},
            "maps": sorted(st.maps),
            "maps_dir": str(st.maps_dir),
            "sessions": len(st.sessions),
            "uptime_s": round(time.time() - st.started, 1),
            "api_revision": API_REVISION,
            "capabilities": CAPABILITIES,
            "jobs": st.jobs.counts(),
            "localize": st.gpu_lock.status(),
            "keeps_incoming": st.archive.enabled,
        }

    @app.get("/maps")
    def maps():
        return {"maps": [{**m.summary(), **_map_extras(m)} for m in st.maps.values()]}

    @app.post("/maps/reload")
    def maps_reload():
        return {"maps": st.reload()}

    @app.get("/maps/{map_id}")
    def map_info(map_id: str):
        m = st.get_map(map_id)
        return {**m.meta, "num_images": len(m.images), "anchors": m.anchors(), **_map_extras(m)}

    @app.patch("/maps/{map_id}")
    def map_patch(map_id: str, request: Request, body: dict = Body(...)):
        """Rename a room (``label``) or attach its place at an external positioning service (``vps``)."""
        m = st.get_map(map_id)
        changes: dict = {}
        try:
            unknown = set(body) - {"label", "vps"}
            if unknown or not body:
                raise ValueError(f"only 'label' and 'vps' can be changed (got {sorted(body)})")
            if "label" in body:
                label = body["label"]
                if label is not None and (not isinstance(label, str) or len(label.strip()) > 80):
                    raise ValueError("label: a text of at most 80 characters, or null")
                changes["label"] = (label or "").strip() or None
            if "vps" in body:
                changes["vps"] = _check_vps(body["vps"], m.meta.get("vps"), _frame_id(m), _device_of(request))
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(422, f"bad room data: {e}")
        m.set_meta(changes)
        return {**m.meta, "num_images": len(m.images), "anchors": m.anchors(), **_map_extras(m)}

    @app.put("/maps/{map_id}/wifi")
    def wifi_put(map_id: str, body: dict = Body(...)):
        """The staff phone tells which Wi-Fi networks it sees in this room: ``{"networks": [{"bssid", "rssi"}]}``.

        Scans add up (the strongest signal per network is kept); ``"replace": true`` starts over.
        Only a hint for *which room* - see wifihint.py. The addresses are never returned by the API.
        """
        m = st.get_map(map_id)
        try:
            unknown = set(body) - {"networks", "replace"}
            if unknown:
                raise ValueError(f"unknown field(s) {sorted(unknown)}")
            seen = wifihint.parse(body.get("networks"), "networks")
            if not seen:
                raise ValueError("no usable network in the list")
        except ValueError as e:
            raise HTTPException(422, f"bad wifi list: {e}")
        m.set_meta({"wifi": wifihint.merge(m.meta.get("wifi"), seen, utc_now(), replace=bool(body.get("replace")))})
        return {"map_id": m.map_id, "wifi": wifihint.public(m.meta.get("wifi"))}

    @app.delete("/maps/{map_id}/wifi")
    def wifi_delete(map_id: str):
        m = st.get_map(map_id)
        had = bool(m.meta.get("wifi"))
        m.set_meta({"wifi": None})
        return {"map_id": m.map_id, "deleted": had, "wifi": None}

    @app.post("/maps/candidates")
    def map_candidates(body: dict = Body(default={})):
        """Which room is this phone probably in? Rooms ordered by the Wi-Fi networks it sees (no picture involved)."""
        try:
            seen = _wifi_seen(body["wifi"]) if body.get("wifi") else {}
        except ValueError as e:
            raise HTTPException(422, f"bad wifi list: {e}")
        maps = [m for m in st.maps.values() if not body.get("only_with_door") or resolve_portal(m)["confirmed"]]
        cands = wifihint.order([{"map_id": m.map_id, "wifi": m.meta.get("wifi"), "visual": None} for m in maps], seen)
        for c in cands:
            lm = st.maps[c["map_id"]]
            c.update(label=lm.meta.get("label"), portal_confirmed=resolve_portal(lm)["confirmed"])
        return {"hint": "wifi" if seen else "none", "networks_sent": len(seen), "candidates": cands}

    @app.post("/maps/{map_id}/vps/bridge")
    def vps_bridge(map_id: str, request: Request, body: dict = Body(...)):
        """Measure the bridge: the phone was located by this server and by the service in one AR session.

        ``{"session_id": "...", "samples": [{"T_arworld_from_service": [[4x4]]}, ...]}`` - a sample may
        also be ``{"camera_in_arworld": pose, "camera_in_service": pose}``. ``location_id`` (and
        ``provider``) name the place when the room has none yet. Instead of ``session_id`` the
        alignment can be sent as ``T_arworld_from_map``.
        """
        m = st.get_map(map_id)
        old = m.meta.get("vps") or {}
        try:
            unknown = set(body) - {"session_id", "T_arworld_from_map", "samples", "location_id", "provider", "note"}
            if unknown:
                raise ValueError(f"unknown field(s) {sorted(unknown)}")
            if "location_id" in body or not old:
                provider, loc = _vps_place(body)
            else:
                provider, loc = old.get("provider"), old.get("location_id")
            if "T_arworld_from_map" in body:
                sim, used, rms, n_obs = _sim3_from_matrix(body["T_arworld_from_map"]), "matrix", None, None
            elif "session_id" in body:
                sim, used, rms = _session_sim(m, str(body["session_id"]))
                n_obs = len((st.sessions.get(str(body["session_id"])) or {}).get("observations") or []) or None
                if sim is None:
                    raise ValueError(
                        "this session has no accepted alignment with the room yet: call /localize with this session_id "
                        "first (not needed in the AR session that recorded the room)")
            else:
                raise ValueError("session_id or T_arworld_from_map is needed")
            door = resolve_portal(m)["_T"]
            entry = bridge.from_samples(
                body.get("samples"), sim.matrix(), None if door is None else door[:3, 3], _frame_id(m),
                _device_of(request), utc_now(), used, rms, "map_origin" if door is None else "door",
                n_obs if used == "session_alignment" else None)
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(422, f"bad bridge: {e}")
        vps = {"provider": provider, "location_id": loc, "bridge": entry, "updated_utc": utc_now()}
        note = body.get("note", old.get("note") if (old.get("provider"), old.get("location_id")) == (provider, loc) else None)
        if note is not None:
            vps["note"] = str(note)[:200]
        m.set_meta({"vps": vps})
        return {"map_id": m.map_id, "frame_id": _frame_id(m), "vps": bridge.public_vps(vps, _frame_id(m))}

    @app.delete("/maps/{map_id}")
    def map_delete(map_id: str):
        """Remove a room. Its folder is moved to ``<maps>/.trash`` - nothing is erased."""
        m = st.get_map(map_id)
        active = st.jobs.active_for(m.map_id)
        if active is not None:
            raise HTTPException(409, f"a job for map {m.map_id!r} is {active.state}: cancel it first (job_id {active.job_id})")
        trash = st.maps_dir / ".trash"
        dest = trash / f"{m.map_id}-{time.strftime('%Y%m%d-%H%M%S')}"
        try:
            trash.mkdir(exist_ok=True)
            for attempt in range(5):
                try:
                    m.path.rename(dest)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(0.3)
        except OSError as e:
            raise HTTPException(500, f"could not move the map folder away: {e}")
        st.maps = {k: v for k, v in st.maps.items() if k != m.map_id}
        for k in [k for k, s in st.sessions.items() if s["map_id"] == m.map_id]:
            del st.sessions[k]
        return {"deleted": m.map_id, "kept_as": f".trash/{dest.name}"}

    # ------------------------------------------- recording upload + jobs --- #
    @app.post("/maps/{map_id}/recording", status_code=202)
    def recording_upload(
        map_id: str,
        video: UploadFile = File(..., description="video.mp4 of the recording"),
        session_jsonl: UploadFile = File(..., description="session.jsonl of the same recording"),
        mesh: UploadFile | None = File(None, description="optional room mesh (OBJ/PLY) of the same AR session"),
        mesh_format: str | None = Form(None),
        replace: bool = Form(False),
        display_rotation_cw: int | None = Form(None),
        device_id: str | None = Form(None),
        label: str | None = Form(None),
        session_id: str | None = Form(None, description="id of the AR session that recorded (the one later sent to /localize)"),
        wifi: str | None = Form(None, description='JSON list of the Wi-Fi networks seen in the room: [{"bssid": "..", "rssi": -52}]'),
        max_frames: int = Form(200),
        detect_openings: bool = Form(True),
    ):
        """Build a map from a room recording in the background. Answers at once with a job."""
        from .recording import parse_session_jsonl, recording_problem

        try:
            check_id(map_id, "map id")
            if device_id:
                check_id(device_id, "device_id")
            if session_id:
                check_id(session_id, "session_id")
        except ValueError as e:
            raise HTTPException(422, str(e))
        if map_id.startswith("."):
            raise HTTPException(422, "a map id must not start with '.'")
        if display_rotation_cw is not None and display_rotation_cw % 90:
            raise HTTPException(422, "display_rotation_cw must be 0, 90, 180 or 270")
        if not 30 <= max_frames <= 400:
            raise HTTPException(422, "max_frames must be between 30 and 400")
        try:
            seen = _wifi_seen(wifi) if wifi else {}
        except ValueError as e:
            raise HTTPException(422, f"bad wifi list: {e}")

        def refuse_if_busy():
            if (map_id in st.maps or (st.maps_dir / map_id).exists()) and not replace:
                raise HTTPException(409, f"map {map_id!r} exists; send replace=true to rebuild it")
            active = st.jobs.active_for(map_id)
            if active is not None:
                raise HTTPException(409, f"a job for map {map_id!r} is already {active.state}: job_id {active.job_id}")

        refuse_if_busy()
        job_id, d = st.jobs.new_job_dir()
        try:
            _save_upload(video, d / "video.mp4", config.max_recording_bytes(), "the recording")
            _save_upload(session_jsonl, d / "session.jsonl", 200 * 2**20, "session.jsonl")
            try:
                slog = parse_session_jsonl(d / "session.jsonl")
            except (OSError, ValueError) as e:
                raise HTTPException(422, f"cannot read session.jsonl: {e}")
            if slog.intrinsics is None or not slog.poses:
                raise HTTPException(422, f"session.jsonl needs a header with intrinsics and pose lines "
                                         f"(found intrinsics: {slog.intrinsics is not None}, poses: {len(slog.poses)})")
            problem = recording_problem(slog)
            if problem:  # say so now, not after minutes of reconstruction
                raise HTTPException(422, problem[1], headers={"X-Error-Code": problem[0]})
            params = {"display_rotation_cw": display_rotation_cw, "device_id": device_id, "label": label,
                      "recording_session_id": session_id,
                      "wifi": wifihint.merge(None, seen, utc_now()) if seen else None,
                      "max_frames": max_frames, "detect_openings": detect_openings, "mesh": None, "mesh_format": mesh_format}
            if mesh is not None:
                mpath = d / _mesh_name(mesh, mesh_format)
                _save_upload(mesh, mpath, MAX_MESH_BYTES, "the mesh")
                params["mesh"] = str(mpath)
            refuse_if_busy()
        except HTTPException as e:
            if st.archive.enabled:  # what was wrong with it can be looked at later
                st.archive.take(d, f"recording-refused-{map_id}", device_id, {"status": e.status_code, "detail": e.detail, "map_id": map_id})
            shutil.rmtree(d, ignore_errors=True)
            raise
        st.jobs.submit(job_id, "build_map", map_id, params)
        return {"job": st.jobs.get(job_id)}

    @app.get("/jobs")
    async def jobs_list(map_id: str | None = None):
        return {"jobs": st.jobs.list(map_id)}

    @app.get("/jobs/{job_id}")
    async def job_get(job_id: str):
        j = st.jobs.get(job_id)
        if j is None:
            raise HTTPException(404, "unknown job")
        return j

    @app.post("/jobs/{job_id}/cancel")
    def job_cancel(job_id: str):
        j = st.jobs.cancel(job_id)
        if j is None:
            raise HTTPException(404, "unknown job")
        return j

    # ------------------------------------------------- room plan + portal --- #
    @app.get("/maps/{map_id}/room")
    def room_get(map_id: str):
        m = st.get_map(map_id)
        return {"map_id": m.map_id, "room": m.room() or empty_room("not computed")}

    @app.get("/maps/{map_id}/model/info")
    def model_info(map_id: str):
        """Numbers of the room's 3D model (size, box, how it was made); 404 when the room has none."""
        m = st.get_map(map_id)
        info = roommodel.load_info(m.path)
        if not info:
            raise HTTPException(404, f"map {m.map_id!r} has no room model (built before server 0.8, or its depth failed): "
                                     f"POST /maps/{m.map_id}/room/rebuild makes one")
        return {"map_id": m.map_id, "frame_id": _frame_id(m), "scale_m_per_unit": m.scale_m_per_unit, "model": info}

    @app.get("/maps/{map_id}/model")
    def model_get(map_id: str, format: str = "bin"):
        """The room as one coloured surface, in the frame of the map. ``format=bin`` (default, see the API notes) or ``ply``."""
        m = st.get_map(map_id)
        if not roommodel.load_info(m.path):
            raise HTTPException(404, f"map {m.map_id!r} has no room model")
        path = m.path / roommodel.MODEL_BIN
        if format == "bin":
            return FileResponse(path, media_type="application/octet-stream", filename=f"{m.map_id}-model.bin",
                                headers={"Cache-Control": "no-cache"})
        if format != "ply":
            raise HTTPException(422, "format must be 'bin' or 'ply'")
        return Response(roommodel.model_ply(roommodel.read_model(path)), media_type="application/octet-stream",
                        headers={"Content-Disposition": f'attachment; filename="{m.map_id}-model.ply"'})

    @app.post("/maps/{map_id}/room/rebuild", status_code=202)
    def room_rebuild(
        map_id: str,
        mesh: UploadFile | None = File(None),
        mesh_format: str | None = Form(None),
        detect_openings: bool = Form(True),
    ):
        m = st.get_map(map_id)
        active = st.jobs.active_for(m.map_id)
        if active is not None:
            raise HTTPException(409, f"a job for map {m.map_id!r} is already {active.state}: job_id {active.job_id}")
        job_id, d = st.jobs.new_job_dir()
        params = {"detect_openings": detect_openings, "mesh": None, "mesh_format": mesh_format}
        try:
            if mesh is not None:
                mpath = d / _mesh_name(mesh, mesh_format)
                _save_upload(mesh, mpath, MAX_MESH_BYTES, "the mesh")
                params["mesh"] = str(mpath)
        except HTTPException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        st.jobs.submit(job_id, "room_plan", m.map_id, params)
        return {"job": st.jobs.get(job_id)}

    @app.get("/maps/{map_id}/portal")
    def portal_get(map_id: str):
        return strip_private(resolve_portal(st.get_map(map_id)))

    @app.put("/maps/{map_id}/portal")
    def portal_put(map_id: str, request: Request, body: dict = Body(...)):
        """The staff accepts a doorway of the room plan as the door: ``{"opening_id": "o1"}`` (``null`` = undo that).

        The latest decision wins: accepting a doorway removes a door placed by hand before.
        """
        m = st.get_map(map_id)
        if "opening_id" not in body:
            raise HTTPException(422, "body needs 'opening_id' (an id from the room plan, or null)")
        oid = body["opening_id"]
        if oid is not None and opening_by_id(m.room(), str(oid)) is None:
            raise HTTPException(404, f"the room plan of map {m.map_id!r} has no opening {oid!r}")
        m.set_portal_selection(None if oid is None else str(oid), _device_of(request))
        if oid is not None:
            m.delete_anchor("portal")
        return strip_private(resolve_portal(m))

    @app.delete("/maps/{map_id}/portal")
    def portal_delete(map_id: str):
        """Remove the door, however it was set (placed by hand or an accepted doorway). The suggestion stays."""
        m = st.get_map(map_id)
        had = m.delete_anchor("portal") | (m.portal_selection() is not None)
        m.set_portal_selection(None)
        return {"deleted": bool(had), "portal": strip_private(resolve_portal(m))}

    @app.put("/maps/{map_id}/scale")
    def map_scale(map_id: str, body: dict = Body(...)):
        m = st.get_map(map_id)
        try:
            m.set_scale(float(body["scale_m_per_unit"]), str(body.get("source", "manual")))
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(422, str(e))
        vps = m.meta.get("vps")
        if vps and vps.get("bridge"):  # it was measured in the old units of the map
            m.set_meta({"vps": {**vps, "bridge": None, "bridge_dropped": {"reason": "scale_changed", "utc": utc_now()}}})
        return m.summary()

    def _find_room(cands: list[LocMap], fr: Frame, seen: dict, intr, device_id, map_camera: bool, max_rooms: int):
        """Try the frame in the candidate rooms, most likely first: Wi-Fi hint, then how alike the pictures are.

        Returns ``(room, result of the frame in that room, the candidates with what happened)``.
        The first room with a good localisation wins; with none, the room with the most inliers.
        """
        visual: dict = {}
        similarity = getattr(st.localizer, "room_similarity", None)
        if similarity is not None:
            try:
                visual = similarity(cands, fr.image)
            except Exception:  # ordering by picture is a help, not a need
                log.warning("visual room similarity failed", exc_info=True)
        ordered = wifihint.order([{"map_id": c.map_id, "wifi": c.meta.get("wifi"), "visual": visual.get(c.map_id)} for c in cands], seen)
        best = None
        for i, c in enumerate(ordered):
            lm = st.maps[c["map_id"]]
            c.update(label=lm.meta.get("label"), tried=False, success=None, quality=None, num_inliers=None)
            if i >= max(1, min(int(max_rooms), MAX_ROOMS_TRIED)) or (best and best[1].success and best[1].quality == "good"):
                continue
            r = st.localizer.localize(lm, fr.image, intr, device_id, map_camera)
            c.update(tried=True, success=bool(r.success), quality=r.quality, num_inliers=int(r.num_inliers))
            if best is None or _rank(r) > _rank(best[1]):
                best = (lm, r)
        return best[0], best[1], ordered

    def _session_sim(m: LocMap, sid: str):
        """``(arworld <- map, how it is known, its position rms)`` of an AR session, or ``(None, "map", None)``."""
        s = st.sessions.get(sid)
        if s and s["map_id"] == m.map_id and s["observations"]:
            al = compute_alignment(m, s["observations"], st.align_opts, include_room=False)
            if al.get("_sim3") is not None:
                return al["_sim3"], "session_alignment", al.get("position_rms_m")
        if m.meta.get("recording_session_id") == sid and m.metric:  # the world of the session that recorded is the map
            return g.Sim3(1.0, np.eye(3), np.zeros(3)), "recording_session", 0.0
        return None, "map", None

    # ---------------------------------------------------------- anchors --- #
    @app.get("/maps/{map_id}/anchors")
    def anchors(map_id: str):
        return {"map_id": map_id, "frame": "map", "anchors": st.get_map(map_id).anchors()}

    @app.get("/maps/{map_id}/anchors/{name}")
    def anchor_get(map_id: str, name: str):
        return _anchor_json(st.get_map(map_id), name)

    @app.put("/maps/{map_id}/anchors/{name}")
    def anchor_put(map_id: str, name: str, request: Request, body: dict = Body(...)):
        """Store a named pose; the anchor ``portal`` is the door placed by the staff. Either in map coordinates::

            {"position": [x, y, z], "quaternion_xyzw": [..]}        (or "rotation_euler_deg")

        or as seen in a running AR session, together with that session's alignment::

            {"ar_pose": {"position": [..], "rotation": [ex, ey, ez]},
             "T_arworld_from_map": [[4x4]]}                         (or "session_id": "...")

        ``width`` and ``height`` (metres) describe the door.

        With ``session_id`` the alignment of that session is used; in the AR session that recorded the
        map (the upload carried the same ``session_id``) no ``/localize`` is needed: its world is the map.
        """
        m = st.get_map(map_id)
        extra: dict = {}
        used, scale = "map", 1.0
        try:
            check_id(name, "anchor name")
            if "ar_pose" in body:
                ap = body["ar_pose"]
                R = (
                    g.quat_to_rotmat(ap["quaternion_xyzw"])
                    if "quaternion_xyzw" in ap
                    else g.viro_euler_to_rotmat(ap.get("rotation", ap.get("rotation_euler_deg", [0, 0, 0])))
                )
                T_ar_from_anchor = g.make_T(R, ap["position"])
                if "T_arworld_from_map" in body:
                    sim, used = _sim3_from_matrix(body["T_arworld_from_map"]), "matrix"
                elif "session_id" in body:
                    sim, used, _ = _session_sim(m, str(body["session_id"]))
                    if sim is None:
                        raise ValueError(
                            "this session has no accepted alignment with the map yet: call /localize with this session_id first "
                            "(not needed in the AR session that recorded the map, when the upload carried the same session_id)")
                else:
                    raise ValueError("ar_pose needs T_arworld_from_map or session_id")
                T = sim.inverse().transform_pose(T_ar_from_anchor)
                scale = sim.scale
            elif "opening_id" in body and "position" not in body:
                raise ValueError(f"to accept a doorway of the room plan send PUT /maps/{m.map_id}/portal with this opening_id")
            else:
                R = (
                    g.quat_to_rotmat(body["quaternion_xyzw"])
                    if "quaternion_xyzw" in body
                    else g.viro_euler_to_rotmat(body.get("rotation_euler_deg", [0, 0, 0]))
                )
                T = g.make_T(R, body["position"])
            if not np.isfinite(T).all():
                raise ValueError("pose contains non-finite numbers")
            for k in ("width", "height"):
                if body.get(k) is not None:
                    extra[k] = round(_door_size(body[k], k) / scale, 4)  # stored in map units, like the pose
            extra["placed_by"] = _device_of(request)
            m.set_anchor(name, T, body.get("note"), extra)
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(422, f"bad anchor: {e}")
        out = {**_anchor_json(m, name), "alignment_used": used}
        if name == "portal":
            out["portal"] = strip_private(resolve_portal(m))
        return out

    @app.delete("/maps/{map_id}/anchors/{name}")
    def anchor_delete(map_id: str, name: str):
        if not st.get_map(map_id).delete_anchor(name):
            raise HTTPException(404, f"no anchor {name!r}")
        return {"deleted": name}

    # ------------------------------------------------------ calibration --- #
    @app.get("/calibration")
    def calibration():
        return {"devices": st.calib.all(), "min_samples": st.calib.min_samples, "max_rel_spread": st.calib.max_rel_spread}

    @app.delete("/calibration/{device_id}")
    def calibration_delete(device_id: str):
        try:
            ok = st.calib.delete(device_id)
        except ValueError as e:
            raise HTTPException(422, str(e))
        if not ok:
            raise HTTPException(404, "unknown device_id")
        return {"deleted": device_id}

    # --------------------------------------------------------- sessions --- #
    @app.get("/sessions/{session_id}")
    def session_get(session_id: str):
        s = st.sessions.get(session_id)
        if not s:
            raise HTTPException(404, "unknown session")
        m = st.get_map(s["map_id"])
        return {
            "session_id": session_id,
            "map_id": s["map_id"],
            "num_observations": len(s["observations"]),
            "alignment": strip_private(compute_alignment(m, s["observations"], st.align_opts)),
        }

    @app.delete("/sessions/{session_id}")
    def session_delete(session_id: str):
        if st.sessions.pop(session_id, None) is None:
            raise HTTPException(404, "unknown session")
        return {"deleted": session_id}

    # ------------------------------------------------------------ align --- #
    @app.post("/align")
    def align(body: dict = Body(...)):
        """Stateless alignment of N observations of one AR session.

        Body: ``{"map_id": "...", "observations": [{"T_cvcam_from_map": [[4x4]],
        "ar_pose": {"position": [..], "rotation": [..]}, "weight": 1.0}, ...]}``.
        ``T_cvcam_from_map`` is ``pose.T_cvcam_from_map`` of a /localize response.
        """
        m = st.get_map(body.get("map_id"))
        try:
            obs = []
            for o in body["observations"]:
                T = np.asarray(o["T_cvcam_from_map"], dtype=float)
                if T.shape != (4, 4):
                    raise ValueError("T_cvcam_from_map must be 4x4")
                obs.append(Observation(T, parse_ar_pose(o["ar_pose"]), float(o.get("weight", 1.0))))
        except (KeyError, ValueError, TypeError) as e:
            raise HTTPException(422, f"bad observations: {e}")
        al = compute_alignment(m, obs, st.align_opts, include_room=bool(body.get("include_room", True)))
        _maybe_persist_scale(m, al, bool(body.get("persist_scale")))
        return {"map_id": m.map_id, "alignment": strip_private(al)}

    def _maybe_persist_scale(m: LocMap, al: dict, persist: bool) -> None:
        al["scale_persisted"] = False
        if persist and al.get("scale_source") == "estimated_from_session" and al.get("scale_reliable"):
            m.set_scale(float(al["scale"]), "ar_session")
            al["scale_persisted"] = True

    # --------------------------------------------------------- localize --- #
    @app.post("/localize")
    def localize(
        request: Request,
        image: UploadFile | None = File(None, description="JPEG/PNG camera image"),
        video: UploadFile | None = File(None, description="short clip; the sharpest frames are used"),
        session_jsonl: UploadFile | None = File(None, description="ViroReact session.jsonl belonging to `video`"),
        map_id: str | None = Form(None),
        fx: float | None = Form(None),
        fy: float | None = Form(None),
        cx: float | None = Form(None),
        cy: float | None = Form(None),
        width: int | None = Form(None),
        height: int | None = Form(None),
        intrinsics_mode: str = Form("auto", description="auto | map (same camera and zoom as the mapping capture)"),
        device_id: str | None = Form(None),
        image_rotation_cw: int | None = Form(None, description="rotate the upload clockwise by 0/90/180/270 to make it upright"),
        ar_pose: str | None = Form(None, description='JSON {"position":[..],"rotation":[..]} (ViroReact camera transform)'),
        ar_position: str | None = Form(None),
        ar_rotation: str | None = Form(None),
        ar_forward: str | None = Form(None),
        ar_up: str | None = Form(None),
        session_id: str | None = Form(None),
        max_frames: int = Form(3),
        persist_scale: bool = Form(False),
        include_room: bool = Form(True, description="add the room plan in AR-world coordinates to the alignment"),
        wifi: str | None = Form(None, description='JSON list of the Wi-Fi networks the phone sees - only orders the candidate rooms'),
        max_rooms: int = Form(3, description="without map_id: how many rooms are tried at most"),
        only_with_door: bool = Form(False, description="without map_id: only rooms whose door was placed by the staff"),
        all_frames: bool = Form(False, description="a clip: localise every picked frame, also after a good one (for measurements)"),
    ):
        t_req = time.perf_counter()
        # which room? given - or the one this AR session is already aligned with - or found below
        room_choice: dict = {"mode": "given", "hint": "none"}
        cands: list[LocMap] = []
        m = None
        if (map_id or "").strip().lower() not in ("", "auto"):
            m = st.get_map(map_id)
        else:
            s_old = st.sessions.get(session_id) if session_id else None
            if s_old and s_old["observations"] and s_old["map_id"] in st.maps:
                m, room_choice["mode"] = st.maps[s_old["map_id"]], "session"
            else:
                cands = [x for x in st.maps.values() if not only_with_door or resolve_portal(x)["confirmed"]]
                if not cands:
                    raise HTTPException(404, "no room to localise in" + (" (none has a door placed by the staff)" if only_with_door and st.maps else ""))
                if len(cands) == 1:
                    m, room_choice["mode"] = cands[0], "only_room"
                else:
                    room_choice["mode"] = "auto"
        seen: dict = {}
        if wifi and m is None:  # a hint must never break a localisation: a bad list is reported and ignored
            try:
                seen = _wifi_seen(wifi)
                room_choice.update(hint="wifi" if seen else "none", networks_sent=len(seen))
            except ValueError as e:
                room_choice.update(hint="invalid", hint_error=str(e))
        if (image is None) == (video is None):
            raise HTTPException(422, "send exactly one of the files `image` or `video`")
        if intrinsics_mode not in ("auto", "map"):
            raise HTTPException(422, "intrinsics_mode must be 'auto' or 'map'")
        rot = (image_rotation_cw or 0) % 360
        if rot % 90:
            raise HTTPException(422, "image_rotation_cw must be 0, 90, 180 or 270")
        try:
            if device_id:
                check_id(device_id, "device_id")
            if session_id:
                check_id(session_id, "session_id")
        except ValueError as e:
            raise HTTPException(422, str(e))

        # AR pose of the request (single image, or a clip taken while standing still)
        T_ar_req = None
        try:
            if ar_pose:
                T_ar_req = parse_ar_pose(json.loads(ar_pose))
            elif ar_position:
                T_ar_req = parse_ar_pose({
                    "position": _floats(ar_position, 3, "ar_position"),
                    "rotation": _floats(ar_rotation, 3, "ar_rotation"),
                    "forward": _floats(ar_forward, 3, "ar_forward"),
                    "up": _floats(ar_up, 3, "ar_up"),
                })
        except (ValueError, TypeError, json.JSONDecodeError) as e:
            raise HTTPException(422, f"bad AR pose: {e}")

        intr = None
        given = [v is not None for v in (fx, fy, cx, cy)]
        if any(given):
            if not all(given):
                raise HTTPException(422, "intrinsics need all of fx, fy, cx, cy")
            intr = dict(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)

        kept = st.archive.new("localize", request.headers.get("x-device-id") or device_id, session_id)
        st.archive.write_json(kept, "request.json", {
            "t": utc_now(), "map_id": map_id, "session_id": session_id, "device_id": device_id,
            "headers": {k: request.headers.get(k) for k in ("x-device-id", "x-device-name", "x-session-id", "x-app-version", "x-device-role")},
            "intrinsics": intr, "intrinsics_mode": intrinsics_mode, "image_rotation_cw": image_rotation_cw, "max_frames": max_frames,
            "ar_pose": ar_pose, "ar_position": ar_position, "ar_rotation": ar_rotation, "ar_forward": ar_forward, "ar_up": ar_up,
            "wifi_networks_sent": len(seen), "max_rooms": max_rooms, "only_with_door": only_with_door, "all_frames": all_frames,
            "upload": "image" if image is not None else "video", "has_session_jsonl": session_jsonl is not None})

        # ---- decode the upload into upright frames (+ per-frame AR poses) ---- #
        load: dict = {"frames_asked": 1, "frames_used": 1, "stopped_early": False}
        frames: list[Frame] = []
        pairing = None
        if image is not None:
            data = image.file.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "image too large")
            st.archive.write_bytes(kept, "image.jpg", data)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise HTTPException(422, "cannot decode `image` (send JPEG or PNG)")
            if intr:
                intr["width"], intr["height"] = intr["width"] or img.shape[1], intr["height"] or img.shape[0]
                f = rotate_intrinsics_cw(intr["fx"], intr["fy"], intr["cx"], intr["cy"], intr["width"], intr["height"], rot)
                intr = dict(zip(("fx", "fy", "cx", "cy", "width", "height"), f))
            frames = [Frame(0, rotate_image_cw(img, rot), None, T_ar_req)]
            pairing = "request" if T_ar_req is not None else None
        else:
            tmp = Path(tempfile.mkdtemp(prefix="clip_", dir=str(_tmp_root())))
            try:
                vpath = tmp / "video.mp4"
                with open(vpath, "wb") as fh:
                    shutil.copyfileobj(video.file, fh, 2**20)
                if vpath.stat().st_size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, "video too large")
                try:
                    if session_jsonl is not None:
                        from .recording import ViroRecordingCapture

                        with open(tmp / "session.jsonl", "wb") as fh:
                            shutil.copyfileobj(session_jsonl.file, fh, 2**20)
                        cap = ViroRecordingCapture(tmp, display_rotation_cw=image_rotation_cw)
                        intr = intr or cap.info.intrinsics
                        pairing = "session_jsonl"
                        decoded = list(cap.frames(step=max(1, (cap.info.num_frames or 1) // 60)))
                    else:
                        cap = VideoCapture(vpath)
                        decoded = [
                            Frame(f.index, rotate_image_cw(f.image, rot), f.timestamp)
                            for f in cap.frames(step=max(1, (cap.info.num_frames or 1) // 60))
                        ]
                        if intr and rot:
                            raise HTTPException(422, "intrinsics with image_rotation_cw are only supported for `image`")
                except (IOError, ValueError) as e:
                    raise HTTPException(422, f"cannot read the clip: {e}")
            finally:
                st.archive.copy(kept, tmp / "video.mp4")
                st.archive.copy(kept, tmp / "session.jsonl")
                shutil.rmtree(tmp, ignore_errors=True)
            if not decoded:
                raise HTTPException(422, "the clip contains no decodable frames")
            asked = max(1, min(int(max_frames), 8))
            known = st.sessions.get(session_id) if session_id else None
            aligned = len(known["observations"]) if known and (m is None or known["map_id"] == m.map_id) else 0
            frames = pick_clip_frames(decoded, frames_for(asked, st.gpu_lock.waiting, aligned))
            load.update(frames_asked=min(asked, len(decoded)), frames_used=len(frames))
            if pairing is None and T_ar_req is not None:
                pairing = "assumed_static"  # one pose for the whole clip

        # ---- localise ---- #
        results = []
        with st.gpu_lock as turn:
            load.update(ahead=turn["ahead"], waited_ms=turn["waited_ms"])
            try:
                rest = frames
                if m is None:  # find the room with the first (sharpest) frame, then go on in that room
                    t_room = time.perf_counter()
                    m, first, tried = _find_room(cands, frames[0], seen, intr, device_id, intrinsics_mode == "map", max_rooms)
                    room_choice.update(candidates=tried, rooms_tried=sum(1 for c in tried if c["tried"]),
                                       elapsed_ms=round((time.perf_counter() - t_room) * 1000, 1))
                    results.append((frames[0], first))
                    rest = frames[1:]
                # One good frame is enough: in a clip that is recognised nearly every frame is, so the others only cost
                # time. The exception is a map without scale whose clip brings an AR pose per frame: its scale comes
                # from frames taken apart, one frame cannot give it.
                every = all_frames or (pairing == "session_jsonl" and m.scale_m_per_unit is None)
                for fr in rest:
                    if not every and any(r.quality == "good" for _, r in results):
                        break
                    results.append((fr, st.localizer.localize(m, fr.image, intr, device_id, intrinsics_mode == "map")))
                load.update(frames_used=len(results), stopped_early=len(results) < len(frames))
            except HTTPException:
                raise
            except Exception as e:  # e.g. CUDA out of memory: report, do not crash the server
                log.exception("localisation crashed")
                raise HTTPException(500, f"localisation error: {type(e).__name__}: {e}")
        room_choice["chosen"] = m.map_id
        best_fr, best = max(results, key=lambda fr_r: _rank(fr_r[1]))
        out = localization_dict(best, m, st.loc_opts)
        out["frames"] = [
            {
                "index": fr.index,
                "timestamp_s": fr.timestamp,
                "success": r.success,
                "quality": r.quality,
                "num_inliers": r.num_inliers,
                "has_ar_pose": (fr.T_world_from_arcam is not None) or (pairing == "assumed_static" and fr is best_fr),
                "T_cvcam_from_map": mat(r.T_cvcam_from_map) if r.T_cvcam_from_map is not None else None,
            }
            for fr, r in results
        ]
        out["best_frame_index"] = best_fr.index

        # ---- alignment to the AR session ---- #
        # Only good frames become observations. In the first run on a phone the good frames put the door within
        # 0-11 cm of each other, the weak ones 1.6-2.4 m off: a weak frame must never place or move a door.
        new_obs, weak = [], 0
        for fr, r in results:
            T_ar = fr.T_world_from_arcam
            if T_ar is None and pairing == "assumed_static" and fr is best_fr:
                T_ar = T_ar_req
            if r.success and T_ar is not None:
                if r.quality == "good":
                    new_obs.append(Observation(r.T_cvcam_from_map, T_ar, float(r.num_inliers)))
                else:
                    weak += 1
        obs = new_obs
        if session_id:
            s = st.session(session_id, m.map_id)
            s["observations"] = (s["observations"] + new_obs)[-SESSION_MAX_OBS:]
            obs = s["observations"]
            out["session"] = {"session_id": session_id, "num_observations": len(obs)}
        has_ar = T_ar_req is not None or pairing == "session_jsonl"
        if has_ar or (session_id and obs):
            al = compute_alignment(m, obs, st.align_opts, include_room=include_room, weak_frames=weak)
            _maybe_persist_scale(m, al, persist_scale)
            al["ar_pose_pairing"] = pairing
            out["alignment"] = strip_private(al)
        else:
            out["alignment"] = None
        out["frame_id"] = _frame_id(m)
        # how far the door moved since the earlier requests of this AR session (numbers for a report)
        out["door_stability"] = door_stability(s["door_track"], out["alignment"], out["frame_id"]) if session_id else None
        out["room_choice"] = room_choice
        # advice for the app's rhythm: an aligned session only refines, and with a line nobody should hurry
        settled = (out.get("alignment") or {}).get("status") == "ok" and ((out.get("alignment") or {}).get("observations_used") or 0) >= 6
        load["next_request_after_s"] = (10.0 if load["ahead"] >= 2 else 5.0) if settled else (2.0 if load["ahead"] >= 2 else 1.0)
        out["load"] = load
        out["elapsed_ms"] = round((time.perf_counter() - t_req) * 1000, 1)
        st.archive.write_json(kept, "response.json", out)
        al_out = out.get("alignment") or {}
        steady = out.get("door_stability") or {}
        row = {
            "device_id": Monitor.resolve_id(request.headers.get("x-device-id") or device_id, request.client.host if request.client else None),
            "session_id": session_id,
            "map_id": m.map_id, "success": bool(best.success), "quality": best.quality, "reason": best.reason,
            "frames": len(results), "num_keypoints": int(best.num_keypoints), "num_matches": int(best.num_matches),
            "num_inliers": int(best.num_inliers), "inlier_ratio": round(float(best.inlier_ratio), 4),
            "elapsed_ms": out["elapsed_ms"], "waited_ms": load.get("waited_ms"),
            "alignment": al_out.get("status"), "observations_used": al_out.get("observations_used"),
            "position_rms_m": al_out.get("position_rms_m"),
            "portal_source": (al_out.get("portal") or {}).get("source"),
            "door_point": steady.get("point"), "door_attempt": steady.get("attempt"),
            "door_shift_m": steady.get("shift_from_previous_m"), "door_shift_from_median_m": steady.get("shift_from_median_m"),
            "door_spread_m": steady.get("spread_m"),
        }
        st.archive.csv_line("localizations.csv", {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row,
                                                  "folder": kept.name if kept else None})
        st.monitor.record_localization({
            **row,
            "position": out["pose"]["position"] if out.get("pose") else None,
            "forward": [float(v) for v in np.asarray(out["pose"]["T_map_from_cvcam"])[:3, 2]] if out.get("pose") else None,
        })
        return out

    return app


def _tmp_root() -> Path:
    d = config.work_dir() / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description="Run the localisation server")
    ap.add_argument("--host", default=config.host(), help="interface to listen on (env LOCSERVER_HOST); "
                    "0.0.0.0 = all, 127.0.0.1 = this PC only")
    ap.add_argument("--port", type=int, default=config.port(), help="TCP port (env LOCSERVER_PORT)")
    ap.add_argument("--name", default=None, help="server name shown in the app (env LOCSERVER_NAME, default: host name)")
    ap.add_argument("--maps-dir", default=None, help=f"default: {config.maps_dir()}")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--access-log", action="store_true", help="print one line per HTTP request (off: the panel shows them)")
    ap.add_argument("--panel", action="store_true", help="also open the monitoring panel in a desktop window")
    ap.add_argument("--keep-incoming", nargs="?", const="1", default=None, metavar="FOLDER",
                    help="keep everything the phones send (clips, recordings, answers) - in FOLDER, or in <work>/incoming "
                         "(env LOCSERVER_KEEP_INCOMING)")
    a = ap.parse_args(argv)
    if a.keep_incoming:
        import os

        os.environ["LOCSERVER_KEEP_INCOMING"] = a.keep_incoming
    config.setup_logging(a.log_level)
    say = lambda *lines: print(*lines, sep="\n", flush=True)  # noqa: E731
    say("", f"AR Portal localization server {__version__} - STARTING ...",
        "  Loading the recognition models. This takes about half a minute.", "")
    if not netinfo.port_free(a.host, a.port):
        other = netinfo.probe_health("127.0.0.1", a.port)
        say(f"COULD NOT START: port {a.port} is already in use.",
            f"  A localization server (version {other.get('version')}) is ALREADY RUNNING on this PC - use that one: "
            f"http://127.0.0.1:{a.port}/ui" if netinfo.is_our_server(other)
            else f"  Another program listens on port {a.port}. Close it, or start this server on another port:  --port {a.port + 1}", "")
        return 3
    # One server per data folder, and before create_app: at its start a server tidies up unfinished builds,
    # which would be the running builds of a server that already works with these folders.
    try:
        locks = instancelock.lock_folders([config.work_dir(), Path(a.maps_dir) if a.maps_dir else config.maps_dir()], port=a.port)
    except instancelock.FolderInUse as e:
        theirs = e.holder.get("port")
        say(f"COULD NOT START: another localization server already works with the data folder {e.folder}",
            f"  It is {instancelock.describe(e.holder)}." + (f" Use that one: http://127.0.0.1:{theirs}/ui" if theirs else ""),
            "  Two servers on one data folder would delete each other's map builds. Close the other one first,",
            "  or give this one its own folders (LOCSERVER_MAPS_DIR and LOCSERVER_WORK).", "")
        return 4
    except OSError as e:  # a folder that cannot be locked at all (an odd file system) must not keep the server from starting
        log.warning("could not lock the data folders (%s) - going on without the protection against a second server", e)
        locks = []
    try:
        app = create_app(maps_dir=Path(a.maps_dir) if a.maps_dir else None, device=a.device, server_name=a.name)
    except Exception as e:  # say it in one line before the long trace
        instancelock.release_all(locks)
        say(f"COULD NOT START: {type(e).__name__}: {e}",
            "  Out of memory? Close other programs that use the graphics card (games) and start again.",
            "  Missing module or file? Run `uv sync` once in this folder (docs/guide.md, Setup).", "")
        raise
    st: State = app.state.locserver
    log.info("device %s (%s), maps %s from %s", st.pipe.device, st.pipe.device_name, sorted(st.maps), st.maps_dir)
    panel_url = f"http://127.0.0.1:{a.port}/ui"

    def announce() -> None:  # only once the server really answers: the banner must not promise what is not there
        for _ in range(300):
            if netinfo.is_our_server(netinfo.probe_health("127.0.0.1", a.port, timeout=1.0)):
                say(*netinfo.ready_lines(a.host, a.port, netinfo.lan_ipv4_addresses(), st.server_name, __version__))
                if a.panel:
                    from .panel import open_panel

                    say(open_panel(panel_url))
                return
            time.sleep(0.2)
        say("The server did not answer on its own port within a minute - see the lines above for the reason.")

    threading.Thread(target=announce, name="locserver-announce", daemon=True).start()
    # no line per request in the window: the panel polls every second and would push the address out of sight
    # (requests are in the panel's log and, with --keep-incoming, in requests.jsonl)
    try:
        uvicorn.run(app, host=a.host, port=a.port, log_level=a.log_level.lower(), access_log=a.access_log)
    finally:  # the system gives the locks up with the process anyway; this is for a caller that lives on
        instancelock.release_all(locks)
    say("", "The server has stopped.", "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
