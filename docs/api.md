# API reference (v1), coordinates and the app

The HTTP API of version 1, how a map is aligned to the phone's AR session, the coordinate conventions, and how the app is expected to call the server. The additions of version 2 (uploads, jobs, rooms, doors, several phones) are in [`api-v2.md`](api-v2.md). Back to the [README](../README.md).

## API reference

Endpoints for the room recording, jobs, room plan, **the door placed by the
staff** (section 5), renaming and deleting a room (section 10), and for the
device list and device log (`/devices`, section 9), are described in
[`docs/api-v2.md`](api-v2.md); everything below is v1 and still valid.
Where both describe the door (`anchors/portal`), the API document is newer.

All responses are JSON. Errors use HTTP status codes with `{"detail": "..."}`
(404 unknown map/anchor, 413 upload too large, 422 bad input).

### `GET /health`

Identity and status. It never touches the models, answers within milliseconds
even while a localisation is running, and works before any map exists — it is
what the app's automatic search and its "connected" indicator call.

```json
{"status": "ok",
 "service": "arportal-localization-server",
 "api_version": 1,
 "api_revision": 7,
 "capabilities": ["recording_upload", "jobs", "room_plan", "auto_portal", "device_log", "monitor_ui", "staff_door", "door_size", "rooms_admin", "service_bridge", "wifi_hint", "several_phones", "room_model", "scan_quality"],
 "server_version": "0.8.0",
 "server_name": "MY-PC",
 "version": "0.8.0", "device": "cuda", "device_name": "NVIDIA GeForce GTX 1050 Ti",
 "vram_mb": {"allocated": 56, "peak": 527},
 "models": {"extractor": "aliked-n16", "matcher": "lightglue-aliked", "max_keypoints": 2048},
 "maps": ["tum_room"], "maps_dir": "C:\\...\\data\\maps", "sessions": 0, "uptime_s": 12.3,
 "jobs": {"running": 0, "queued": 0}}
```

| Field | Meaning |
|---|---|
| `service` | constant `"arportal-localization-server"`; a client must reject a host that answers anything else |
| `api_version` | integer, increased only when the API changes incompatibly |
| `api_revision`, `capabilities` | what was added since without breaking anything: check a capability name before using a v2 feature ([`docs/api-v2.md`](api-v2.md)) |
| `server_version` | version of this package (`version` is the same value, kept for older clients) |
| `server_name` | the PC's host name, or `--name` / `LOCSERVER_NAME` — shown in the app's status indicator |
| `status` | `"ok"` whenever the server answers |
| `maps` | ids of the loaded maps (may be empty) |

### `GET /maps` · `GET /maps/{map_id}` · `POST /maps/reload`

`GET /maps` lists the loaded maps with `metric`, `scale_m_per_unit`,
`num_images`, `num_points3D` and anchor names. `GET /maps/{map_id}` returns the
full `map.json` plus the anchors. `POST /maps/reload` rescans the maps
directory (after building a map while the server is running).

### Anchors: `GET|PUT|DELETE /maps/{map_id}/anchors/{name}` · `GET /maps/{map_id}/anchors`

An anchor is a named rigid pose in map coordinates — the doorway's predefined
position lives here as anchor `portal`. Two ways to store one:

```powershell
# 1. directly in map coordinates (rotation optional: quaternion_xyzw or rotation_euler_deg)
curl.exe -X PUT http://localhost:8077/maps/room/anchors/portal -H "Content-Type: application/json" -d '{\"position\": [2.0, 0.0, -3.0], \"rotation_euler_deg\": [0, 90, 0], \"note\": \"doorway\"}'

# 2. authoring from the app: "the doorway is HERE in my current AR session"
#    (pose of the doorway in AR world + the alignment of that session)
curl.exe -X PUT http://localhost:8077/maps/room/anchors/portal -H "Content-Type: application/json" -d '{\"ar_pose\": {\"position\": [0.4, 0.0, -2.1], \"rotation\": [0, 35, 0]}, \"session_id\": \"author-1\"}'
```

In form 2 the alignment is taken from `session_id` (a session that already has
a complete alignment) or passed explicitly as `"T_arworld_from_map": [[4x4]]`.
The second form is how the portal position is "predefined" in practice: once,
at authoring time, somebody places the doorway by hand in AR and stores it;
every later session restores it automatically.

`GET` returns `{"map_id", "name", "frame": "map", "position": [x,y,z],
"quaternion_xyzw": [x,y,z,w], "note", "updated_utc"}`.

### `POST /localize` (multipart/form-data)

| Field | Type | Meaning |
|---|---|---|
| `image` | file | JPEG/PNG camera image. Exactly one of `image` / `video`. |
| `video` | file | short clip; the sharpest frame of each of `max_frames` (default 3) equal parts is localised, up to the first `good` one (`all_frames=1`: all of them) |
| `session_jsonl` | file | ViroReact `session.jsonl` belonging to `video`: gives per-frame AR poses and intrinsics |
| `map_id` | text | may be omitted if exactly one map is loaded |
| `fx, fy, cx, cy` | numbers | optional intrinsics of the uploaded image in pixels; `width, height` if they refer to another resolution |
| `intrinsics_mode` | `auto` \| `map` | `map`: the image comes from the same camera and zoom as the mapping capture |
| `device_id` | text | enables the per-device focal-length cache (see below) |
| `image_rotation_cw` | 0/90/180/270 | rotate the upload clockwise by this to make it upright (intrinsics are rotated with it) |
| `ar_pose` | JSON text | AR camera pose of this frame: `{"position":[x,y,z], "forward":[..], "up":[..]}` or `{"position":[..], "rotation":[ex,ey,ez]}` — exactly what ViroReact's `onCameraTransformUpdate` delivers |
| `ar_position`, `ar_rotation`, `ar_forward`, `ar_up` | `"x,y,z"` | the same as separate fields |
| `session_id` | text | accumulate observations of one app session (see alignment) |
| `persist_scale` | bool | store a reliably estimated scale in the map |

```powershell
curl.exe -F "image=@frame.jpg" -F "map_id=room" -F "device_id=pixel7" -F "session_id=run42" `
  -F "ar_pose={\"position\":[0.5,1.5,-1.0],\"forward\":[-1,0,0],\"up\":[0,1,0]}" http://<pc-ip>:8077/localize
```

Response (shortened):

```json
{
  "success": true,
  "quality": "good",
  "reason": null,
  "map_id": "room", "map_metric": false, "map_scale_m_per_unit": null,
  "pose": {
    "T_map_from_cvcam": [[..4x4..]],   "T_cvcam_from_map": [[..4x4..]],
    "T_map_from_arcam": [[..4x4..]],
    "position": [x, y, z],             "quaternion_xyzw": [x, y, z, w],
    "quaternion_xyzw_arcam": [x, y, z, w]
  },
  "num_keypoints": 1432, "num_matches": 612, "num_inliers": 388, "inlier_ratio": 0.634,
  "reprojection_error_px": {"mean": 1.9, "median": 1.6},
  "intrinsics_used": {"fx": 742.1, "fy": 742.1, "cx": 512.0, "cy": 384.0, "width": 1024, "height": 768, "hfov_deg": 69.2},
  "intrinsics_source": "estimated",
  "working_size": [1024, 768],
  "retrieved": [{"image": "000412.jpg", "matches_3d": 231}, "..."],
  "thresholds": {"good": {"min_inliers": 60, "min_inliers_if_focal_estimated": 100, "min_inlier_ratio": 0.25},
                 "weak": {"min_inliers": 25, "min_inliers_if_focal_estimated": 40}, "ransac_max_error_px": 8.0},
  "timings_ms": {"extract": 150.2, "retrieve": 1.1, "match": 820.4, "pose": 9.8, "total": 985.0},
  "frames": [{"index": 0, "success": true, "quality": "good", "num_inliers": 388, "has_ar_pose": true, "T_cvcam_from_map": [[...]]}],
  "session": {"session_id": "run42", "num_observations": 3},
  "alignment": { "...": "see below" },
  "elapsed_ms": 1012.4
}
```

`pose` is the camera in the map: `T_map_from_cvcam` with OpenCV camera axes,
`T_map_from_arcam` the same camera with ViroReact/OpenGL axes; `position` is the
camera centre (identical for both); `quaternion_xyzw` belongs to
`T_map_from_cvcam`, `quaternion_xyzw_arcam` to `T_map_from_arcam`. Intrinsics
and reprojection errors refer to `working_size` (the image after rotation and
down-scaling to the map's `image_max_size`); the pose does not depend on it.

#### Quality verdict

| `quality` | Rule | Meaning for the client |
|---|---|---|
| `good` | inliers ≥ 60 (≥ 100 if the focal length was estimated) **and** inlier ratio ≥ 0.25 | use the pose |
| `weak` | inliers ≥ 25 (≥ 40 if the focal length was estimated) | plausible, not more: the server does not use it for the alignment (weak frames put the door 1.6-2.4 m off in the first run on a phone); send more frames |
| `failed` | anything else (`success: false`, `pose: null`, `reason` says why) | not this room / view not mapped / too dark or blurred |

Inliers are 2D–3D correspondences within 8 px of the PnP solution at the
working resolution. A pose whose estimated horizontal field of view is outside
25°–130° is rejected. The thresholds are returned with every response and are
set in `LocalizeOptions` (`src/locserver/localize.py`).

#### Intrinsics

The server works without intrinsics. In order of preference it uses: the
intrinsics sent with the request → `intrinsics_mode=map` (the map's own
self-calibrated camera) → the cached calibration of `device_id` → estimating
the focal length inside PnP (principal point assumed at the image centre, no
distortion). `intrinsics_source` says which one was used.

Estimating the focal length from one image costs accuracy (see measured
numbers), mostly along the viewing direction. Therefore, when `device_id` is
sent, every `good` result with an estimated focal length adds one sample to a
per-device calibration; after 5 samples that agree within 3 % (robust spread)
it is locked and used as fixed intrinsics from then on (`GET /calibration`,
`DELETE /calibration/{device_id}`). Calibrations are per aspect ratio, because
a cropped video stream has a different field of view than a photo.

A ViroReact recording carries the real intrinsics in `session.jsonl`; when it
is uploaded with the clip they are used automatically.

### Alignment to the AR session

What the app needs is not the camera pose in the map but the transform from
the map to **its current AR world**, which is different in every session. When
an AR camera pose accompanies the image, the response contains:

```json
"alignment": {
  "status": "ok",
  "T_arworld_from_map": [[..4x4 similarity: upper-left 3x3 = scale * R ..]],
  "scale": 1.0,
  "scale_source": "map_metric",
  "scale_reliable": true,
  "rotation_quaternion_xyzw": [x, y, z, w], "translation": [x, y, z],
  "observations_total": 1, "observations_used": 1, "inlier_mask": [true],
  "position_rms_m": 0.0, "rotation_max_deg": 0.0, "baseline_m": 0.0, "scale_rel_std": null,
  "anchors": {
    "portal": {"position": [-2.5, 0.0, -1.0], "rotation_euler_deg": [0, 90, 0], "quaternion_xyzw": [0, 0.7071, 0, 0.7071]}
  },
  "ar_pose_pairing": "request", "scale_persisted": false
}
```

Only frames of quality `good` are observations of the alignment. With weak
frames only and no earlier good frame of the session the answer is `"status":
"failed", "reason_code": "weak_only", "T_arworld_from_map": null` and has no
door (docs/api-v2.md, section 6).

`anchors.<name>.position` (metres) and `rotation_euler_deg` can be passed
straight to `<ViroNode position={...} rotation={...}>`; the node's content must
be authored in metres with scale 1.

`scale_source` / `status`:

| Situation | Result |
|---|---|
| metric map (`map_metric`) | one frame is enough: `status: "ok"` |
| non-metric map whose scale was calibrated before (`map_calibrated`) | one frame is enough |
| non-metric map, ≥ 2 frames of this session taken ≥ 0.15 m apart | scale estimated from the AR tracking (`estimated_from_session`), `status: "ok"` |
| non-metric map, one frame or no camera travel | `status: "scale_unknown"`: only the rotation is known, `T_arworld_from_map` is `null`, `anchors` is empty |

Multi-frame estimation (`src/locserver/geometry.py: align_observations`): each
observation pairs a localised frame with the AR pose of the same instant. The
rotation is the chordal mean of the per-frame rotations; scale and translation
are a least-squares fit of the camera centres given that rotation; outliers are
removed by RANSAC over all minimal sets (an observation is an inlier if its
camera centre fits within 0.10 m and its rotation within 5°). Plain Umeyama on
the camera centres alone is deliberately not used: users walk roughly straight,
and collinear points leave the rotation about the walking direction undefined.

`scale_reliable` is true when the camera travelled ≥ 0.5 m among ≥ 3 inlier
frames and the estimated relative scale uncertainty (`scale_rel_std`) is ≤ 5 %.
With `persist_scale=true` such a scale is written to the map
(`scale_source: "ar_session"`), after which single frames suffice. A scale can
also be set by hand: `PUT /maps/{map_id}/scale {"scale_m_per_unit": 0.37}`.

Two ways to supply several observations:

* **session id** — send `session_id` with every `/localize` call of one app
  run. The server keeps the observations (30 min idle timeout, last 60) and
  every response carries the alignment over all of them.
  `GET /sessions/{id}` returns the current alignment, `DELETE` forgets it.
  Start a new id whenever the AR session restarts (its world frame changes).
* **stateless** — `POST /align` with the observations collected by the client:

```json
{"map_id": "room", "persist_scale": false, "observations": [
   {"T_cvcam_from_map": [[..from pose.T_cvcam_from_map..]], "ar_pose": {"position": [..], "forward": [..], "up": [..]}, "weight": 388},
   {"T_cvcam_from_map": [[...]], "ar_pose": {"position": [..], "rotation": [..]}}
]}
```

A clip uploaded together with its `session.jsonl` contains one AR pose per
frame. For a map without scale every picked frame is localised, so a single
request yields several observations. For other maps the clip is answered at
its first good frame (one observation) unless `all_frames=1` is sent.

## Coordinate conventions

**Notation.** `T_a_from_b` is a 4×4 matrix that maps homogeneous column vectors
from frame `b` to frame `a`: `X_a = T_a_from_b · X_b`. Its last column is the
origin of `b` expressed in `a`. Matrices are JSON arrays of 4 rows (row-major).
Quaternions are `[x, y, z, w]` (unit, Hamilton) and every JSON key holding one
ends in `_xyzw`.

| Frame | Axes | Units |
|---|---|---|
| `map` | the SfM model (COLMAP "world"); right-handed, orientation arbitrary unless built from an AR recording (then y up) | metres if `metric`, else arbitrary "map units" |
| `cvcam` | camera, COLMAP/OpenCV: **x right, y down, z forward** (into the scene) | as the map |
| `arcam` | camera, ViroReact/ARCore/OpenGL: **x right, y up, looking along −z** | metres |
| `arworld` | AR session world: right-handed, **y up** (gravity), origin and heading where tracking started | metres |
| `anchor` | object frame, ViroReact convention: x right, y up, +z out of the front face | metres |

The two camera conventions differ by a 180° turn about x:

```
X_arcam = diag(1, −1, −1) · X_cvcam
```

Pixel coordinates follow COLMAP: the centre of the top-left pixel is
(0.5, 0.5), `u = fx·x/z + cx`, `v = fy·y/z + cy` with (x, y, z) in `cvcam`.

**ViroReact rotations.** `rotation={[x, y, z]}` is in degrees and means

```
R = Rz(z) · Ry(y) · Rx(x)        (rotate about the fixed X axis first, then Y, then Z)
```

for column vectors in a right-handed frame. This was read from the renderer
source (`VROQuaternion::VROQuaternion(x, y, z)` in ReactVision/virocore builds
`q = qz ⊗ qy ⊗ qx`; `VROQuaternion::toEuler()`, which produces the `rotation`
of the camera callbacks, is its inverse with y limited to ±90°). The camera
callbacks report `position`, `rotation`, `forward = R·(0,0,−1)` and
`up = R·(0,1,0)` of the renderer camera. The server accepts either
`forward` + `up` (preferred: no Euler ambiguity, no gimbal lock) or `rotation`.

**The alignment formula.** With the PnP result `T_cvcam_from_map = [R_c | t_c]`
(map units), the AR camera pose `T_arworld_from_arcam = [R_a | p_a]` (metres)
and `s` metres per map unit:

```
X_arworld = s · R · X_map + t        R = R_a · diag(1,−1,−1) · R_c
                                     t = s · R_a · diag(1,−1,−1) · t_c + p_a
anchor in AR world:   position = s · R · p_anchor + t,    rotation = R · R_anchor
```

### Worked example

A metric map with y up; the portal anchor is at `[2, 0, −3]` in the map with
identity rotation (the doorway faces map +z).

1. The server localises a photo: the camera is at `[2, 1.5, 0]` in the map,
   upright, looking along map −z — i.e. straight at the doorway from 3 m,
   1.5 m above the floor. In COLMAP form:

   ```
   T_cvcam_from_map = [[1,  0,  0, −2.0],
                       [0, −1,  0,  1.5],
                       [0,  0, −1,  0.0],
                       [0,  0,  0,  1  ]]
   ```

2. In today's AR session ViroReact reports for the same instant
   `position = [0.5, 1.5, −1]`, `rotation = [0, 90, 0]` (so `forward = [−1, 0, 0]`,
   `up = [0, 1, 0]`): this session started with a different origin and heading.

3. `R = R_y(90°) · diag(1,−1,−1) · diag(1,−1,−1) = R_y(90°)` and
   `t = R_y(90°)·diag(1,−1,−1)·[−2, 1.5, 0] + [0.5, 1.5, −1] = [0.5, 0, 1]`:

   ```
   T_arworld_from_map = [[ 0, 0, 1, 0.5],
                         [ 0, 1, 0, 0  ],
                         [−1, 0, 0, 1  ],
                         [ 0, 0, 0, 1  ]]
   ```

4. Portal in the AR world: `R_y(90°)·[2, 0, −3] + [0.5, 0, 1] = [−2.5, 0, −1]`,
   rotation `[0, 90, 0]`. Check: the camera at `[0.5, 1.5, −1]` looks along −x;
   the portal is 3 m further along −x and 1.5 m lower — the same relation as in
   the map. The app renders
   `<ViroNode position={[-2.5, 0, -1]} rotation={[0, 90, 0]}>`.

This exact example is the test `test_localize_worked_example_from_readme`.

## How the mobile app is expected to call it

One-time authoring (per room):

1. Record the room, build the map on the PC (`locserver-build-map`), start the server.
2. In an authoring screen of the app: localise a few frames with a `session_id`
   until `alignment.status == "ok"`, let the author place the doorway in AR,
   then `PUT /maps/{map}/anchors/portal` with the doorway's AR pose and the
   `session_id`. (Or put map coordinates there by hand.)

Every normal session:

```
start AR session, wait until tracking is NORMAL
repeat every ~1–2 s while the user looks around / walks:
    frame    = current camera image (see note below)
    cam      = latest onCameraTransformUpdate value, captured at the same moment
    response = POST /localize  {image, map_id, device_id, session_id, ar_pose: cam}
    if response.alignment.status == "ok" and
       (response.quality == "good" or response.alignment.observations_used >= 3):
        p = response.alignment.anchors.portal
        show <ViroNode position={p.position} rotation={p.rotation_euler_deg}> … doorway … </ViroNode>
        stop (or keep refining every few seconds and update if the pose moves < 0.3 m)
on failure: keep trying; after ~10 s tell the user to look at a textured part of the room
```

Fetch example (React Native):

```js
const body = new FormData();
body.append('image', {uri: fileUri, name: 'frame.jpg', type: 'image/jpeg'});
body.append('map_id', 'room');
body.append('device_id', 'pixel7-arframe');
body.append('session_id', sessionId);            // new id for every AR session start
body.append('ar_pose', JSON.stringify({position: cam.position, forward: cam.forward, up: cam.up}));
const res = await fetch(`${serverUrl}/localize`, {method: 'POST', body});
const {success, quality, alignment} = await res.json();
```

Notes for the app side:

* **Pairing matters.** The AR pose must belong to the very same instant as the
  image. A 100 ms mismatch while walking at 1 m/s is a 10 cm error. Capture the
  pose immediately before/after grabbing the frame and ask the user to hold
  still for the shot, or use the recording (`video.mp4` + `session.jsonl`),
  where each frame has its own pose.
* **Frame source.** ViroReact has no public "grab camera frame" call. The
  expected source is a ~1 s `startRecording()`/`stopRecording()` clip uploaded
  as `video` + `session_jsonl`. A screenshot of the AR view
  (`takeScreenshot`) also works as `image` as long as no virtual content is
  drawn over it; its field of view differs from the raw camera image, which
  the focal-length estimation / `device_id` cache absorbs.
* **Image orientation.** The server expects an upright image (as the user sees
  the scene). If you send a raw sensor image (landscape while the phone is held
  in portrait) add `image_rotation_cw=90` (or 270, depending on the device).
* **Cleartext HTTP.** Android blocks `http://` by default in release builds:
  allow it for the server's address (`android:usesCleartextTraffic="true"` or a
  network security config) — LAN only, there is no authentication.
* **Drift.** ARCore's world drifts slowly; re-localising every 10–20 s and
  re-placing the doorway only when it moved noticeably keeps it locked.
