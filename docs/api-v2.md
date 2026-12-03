# API v2 — room recording, room plan, automatic doorway

**Status: implemented (2026-11-20), not yet tried with a recording from a
phone.** The table at the end says what was verified and how. Shapes may still
gain fields, but documented fields will not change meaning without a note in
the change log at the bottom.

Everything in the [v1 reference](api.md) stays valid.
v2 only **adds** endpoints and response fields.

Contents: [compatibility](#1-compatibility) · [recording upload](#2-upload-a-room-recording) ·
[jobs](#3-jobs-progress-of-a-build) · [room plan](#4-room-plan) · [portal](#5-portal-automatic-doorway) ·
[/localize additions](#6-localize-additions) · [client flows](#7-client-flows) · [status](#8-implementation-status) ·
[devices and device log](#9-devices-and-device-log) · [3D model and scan quality](#14-the-room-in-3d-and-the-verdict-on-the-scan)

---

## 1. Compatibility

* `api_version` in `GET /health` **stays `1`**: every v1 request and response
  keeps its meaning, so an app built against v1 keeps working. (The current app
  accepts only `api_version == 1`; bumping it would lock that build out for no
  benefit.)
* v2 features are announced in `GET /health`:

```json
{
  "status": "ok", "service": "arportal-localization-server", "api_version": 1,
  "api_revision": 7,
  "capabilities": ["recording_upload", "jobs", "room_plan", "auto_portal", "device_log", "monitor_ui", "staff_door", "door_size", "rooms_admin", "service_bridge", "wifi_hint", "several_phones", "room_model", "scan_quality"],
  "jobs": {"running": 1, "queued": 0},
  "...": "all v1 fields unchanged"
}
```

  A client that needs a v2 feature checks `capabilities` (absent on a v1
  server → treat as empty list). `staff_door` (server 0.4.0): the door placed
  by the staff carries its size, can be saved in the recording's own AR session
  and comes with `confirmed` / `suggested` (section 5). `rooms_admin`: rename
  and delete a room (section 10). `service_bridge` (revision 4): one door per
  room for every way of recognising it; `frame_id`; the bridge to an external
  positioning service (section 11). `wifi_hint` (revision 5): `/localize`
  finds the room itself when `map_id` is left out, and Wi-Fi networks can be
  sent as a hint for which room (section 12). `several_phones` (revision
  6): a fair line for `/localize`, `load` in its answer (section 13).
  `room_model` and `scan_quality` (revision 7): the room as a coloured 3D
  surface, and the verdict on the scan (section 14).
* Errors are unchanged: HTTP status + `{"detail": "text"}`.
* Units and frames are unchanged: metres, right-handed, `T_a_from_b`,
  quaternions `[x, y, z, w]`, `rotation_euler_deg` = ViroReact Euler degrees
  (`R = Rz·Ry·Rx`), usable directly as a `ViroNode` `rotation`.

---

## 2. Upload a room recording

```
POST /maps/{map_id}/recording        multipart/form-data        -> 202 {"job": Job}
```

The app records the room once (video + ARCore poses) and uploads it. The
server builds the map **in the background** and answers immediately.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `video` | file | yes | `video.mp4` of the recording (H.264) |
| `session_jsonl` | file | yes | `session.jsonl` of the same recording: header with intrinsics, one `pose` line per video frame (the format `/localize` already accepts) |
| `mesh` | file | no | room mesh of the same AR session (see below). Optional; a recording without it is fully supported |
| `mesh_format` | text | no | hint when the file name has no usable extension: `obj` \| `ply` |
| `replace` | bool | no (false) | allow replacing an existing map with this id |
| `display_rotation_cw` | 0/90/180/270 | no | only if the video's orientation tag is wrong: rotate frames clockwise by this to make them upright |
| `device_id` | text | no | stored in the map; same meaning as in `/localize` |
| `label` | text | no | human-readable name shown in `/maps` |
| `wifi` | JSON text | no | the Wi-Fi networks seen in the room, `[{"bssid": "..", "rssi": -52}]` - only a hint for which room (section 12) |
| `session_id` | text | no | id of the **AR session that is recording** (same character rule as `map_id`). Send it and the staff can save the door in this same session without a `/localize` first (section 5). Use a new id whenever the AR session starts anew (app start, tracking reset) |
| `max_frames` | int | no (200) | upper bound of frames used for the map (build time grows with it), 30–400 |
| `detect_openings` | bool | no (true) | run the doorway search |

`map_id`: letters, digits, `_`, `-` (1–64 characters), as in v1.

Responses:

| Status | When |
|---|---|
| `202` + `{"job": Job}` | accepted; poll the job |
| `409` | the map exists and `replace` is not true, **or** a build for this `map_id` is already queued/running (`detail` contains its `job_id`) |
| `413` | upload larger than the limit (default 2048 MB, env `LOCSERVER_MAX_RECORDING_MB`) |
| `422` | missing file, unreadable `session.jsonl` (no intrinsics header / no pose lines), bad `map_id`, **or a recording that cannot become a map** - see below |

**A recording that cannot work is refused at once** (since server 0.3.0), not
after minutes of reconstruction. The answer is `422` with the reason as a
sentence for the user in `detail` and a fixed word in the response header
`X-Error-Code`:

| `X-Error-Code` | Rule (from the pose lines of `session.jsonl`) | Example of `detail` |
|---|---|---|
| `recording_too_short` | fewer than 30 pose lines, or less than 3 s between the first and the last | `the recording is too short to build a map: 0.9 s, 15 frames (at least 3 s and 30 frames are needed). Record while walking through the room - one to two minutes is a good length` |
| `too_little_motion` | the camera positions span less than 0.30 m | `the phone hardly moved during the recording: 6 cm (at least 30 cm are needed). Turning on the spot is not enough - walk through the room and along the walls while recording` |

These are floors, not a promise: a recording that passes them can still fail in
the build (`job.error`) or give a thin map (`job.result.warnings`).

Only cheap checks happen before the `202`; everything else is reported through
the job. The previous map with the same id (if any) stays loaded and usable
until the new one has been built successfully; a failed or cancelled build
changes nothing.

### What the recording has to contain

* 60–120 s, the user **walks** slowly through the room (an arc or a loop of a
  few metres) while looking at the walls; every wall, the floor–wall edges and
  the room corners should be seen at least once. Turning on the spot is not
  enough: without sideways movement the map has no parallax, its 3D points are
  unreliable and the walls end up in the wrong place (measured on the test
  sequence, see [Maps and room plans](maps.md)).
* The door: fully in view (both jambs, the top, the floor in front of it) from
  at least two positions ≥ 1.5 m away. Record it in the state it will have when
  the portal is used (open or closed) — a closed door is found by the image
  detector, an open one also by geometry.
* ARCore tracking must be `NORMAL` during the recording (poses are used as
  metric, gravity-aligned ground truth).

### How the files are read

As written by the phone ([`app/docs/capture-format.md`](https://github.com/BRANDAY/markerless-ar-vr-portal/blob/main/app/docs/capture-format.md) of the app's repository; checked on two captures
of a Xiaomi 14 Ultra, 2026-11-20 - `tests/test_device_capture.py`):

* The video frames are stored in the sensor's orientation (1920 x 1080
  landscape) with a rotation tag of 90 degrees clockwise, and the intrinsics of
  the header belong to those stored pixels; the pose of a frame is that of the
  camera of the **upright** picture. The server turns every frame upright by the
  container's tag and the intrinsics with it (`fx' = fy`, `fy' = fx`,
  `cx' = height - cy`, `cy' = cx`). On the two captures the poses then predict
  the motion of image features to about 1 px; with any other orientation the
  error is more than ten times larger (12 to 17 times). `display_rotation_cw` overrides the tag and is
  not needed for these files.
* The n-th `pose` line belongs to the n-th frame. Frames and poses are paired by
  number when their counts are equal, otherwise by time (`t - t(first pose)`
  against the frame time of the container, which agreed to 0.1 ms). The frame
  rate may vary (33-133 ms between frames were seen).
* `orientation` is `[x, y, z, w]`, camera to world. `gravity` and the `imu`
  lines are not used (the AR world is gravity-aligned already), so the zero
  `gravity` of the first pose line does no harm.
* The same holds for the clip sent to `/localize`.

### Coordinate frame of a recording-built map

The map frame **is the AR world frame of the recording session**: metres, +Y up
(gravity), origin where that session started. Consequence: as long as the app
has not restarted the AR session after recording, the room plan from
`GET /maps/{map_id}/room` can be drawn directly, without `/localize`.
In any later session use the plan returned by `/localize` (section 6).

### `mesh` (optional)

Geometry of the room as the phone reconstructed it (ViroReact world mesh
snapshot). Requirements: vertex coordinates in the AR world frame of the
**same** session as the recording, metres. Accepted containers: Wavefront OBJ
(`v`, `f`) and PLY (ASCII or binary little-endian, `vertex` + optional `face`).
The app sends `world_mesh.ply` with `mesh_format=ply`: binary little-endian,
vertex properties `float x, y, z, confidence`, faces as
`list uchar int vertex_indices` ([`app/docs/capture-format.md`](https://github.com/BRANDAY/markerless-ar-vr-portal/blob/main/app/docs/capture-format.md) of the app's repository, section 5). That
layout is read (extra vertex properties such as `confidence` are skipped);
checked with the two meshes of the first phone captures, converted the way the
app converts them (6,560 and 50,321 vertices). What has **not** been seen yet is
a mesh uploaded together with a full recording, i.e. how well it agrees with
the camera poses and how much it improves the plan. An
unreadable or empty mesh never fails the build: it is ignored and reported in
`job.result.warnings`.

---

## 3. Jobs: progress of a build

```
GET  /jobs/{job_id}            -> Job
GET  /jobs?map_id=room         -> {"jobs": [Job, ...]}      newest first, map_id optional
POST /jobs/{job_id}/cancel     -> Job                        (no effect on a finished job)
```

```json
{
  "job_id": "b3f9c2a17d04",
  "kind": "build_map",
  "map_id": "room",
  "state": "running",
  "stage": "matching",
  "stage_index": 3,
  "stage_count": 8,
  "stage_progress": 0.41,
  "progress": 0.24,
  "message": "matched 410 of 1000 image pairs",
  "queue_position": 0,
  "created_utc": "2026-11-20T18:02:11Z",
  "started_utc": "2026-11-20T18:02:12Z",
  "finished_utc": null,
  "elapsed_s": 212.4,
  "eta_s": 380,
  "error": null,
  "result": null
}
```

| Field | Meaning |
|---|---|
| `kind` | `build_map` (recording upload) or `room_plan` (plan recomputed for an existing map) |
| `state` | `queued` → `running` → `succeeded` \| `failed` \| `cancelled`. The last three are final |
| `stage` | current stage, see table; `null` while queued |
| `stage_index` / `stage_count` | 1-based position of the stage, for "step 3 of 8" |
| `stage_progress` | 0..1 inside the stage |
| `progress` | 0..1 overall, never decreases, `1.0` only when `state == "succeeded"` — show this as the percentage |
| `message` | one short English line for a debug overlay |
| `queue_position` | 0 = running or next; jobs run one at a time |
| `eta_s` | remaining seconds, `null` when unknown (always `null` while queued, and in the first seconds of a build). From server 0.7.1 it follows the pace the build itself shows and the amount of work (frames, image pairs); a scan of 85 s takes about 20 minutes on the reference PC - show it as minutes and keep polling for as long as `state` is `running` |
| `error` | `null` or `{"code": "...", "message": "..."}` when `state == "failed"` |
| `result` | `null` until `succeeded`, then the summary below |

Stages of `build_map` (weights = share of `progress`; measured on the test
sequence the whole build took 13 min on a GTX 1050 Ti):

| # | `stage` | Share | What happens |
|---|---|---|---|
| 1 | `frames` | 5 % | decode the video, pick sharp frames, pair them with poses |
| 2 | `features` | 5 % | local features of every frame |
| 3 | `matching` | 35 % | feature matching between frame pairs |
| 4 | `sfm` | 35 % | structure from motion + metric alignment to the ARCore poses |
| 5 | `depth` | 10 % | dense depth of every frame that shows something new, bent onto the map points |
| 6 | `room_plan` | 8 % | floor, walls, corners, door openings |
| 7 | `model` | 4 % | the room as one coloured surface (section 14) |
| 8 | `finalize` | 2 % | write the map, load it into the server |

The shares are the starting point; from server 0.7.1 the server sets them from
the amount of work once the frames are chosen. `room_plan` jobs have only
stages `depth`, `room_plan`, `model`, `finalize`. Since server 0.8.0 the stage
`model` exists (revision 7): a client that shows "step 3 of 7" must take
`stage_count` from the job, not from this table.

`error.code`:

| Code | Meaning for the user |
|---|---|
| `bad_recording` | the video or `session.jsonl` cannot be read / do not belong together |
| `too_few_frames` | too short or too blurred |
| `sfm_failed` | the room could not be reconstructed (too little texture or overlap) — record again, slower |
| `out_of_memory` | GPU/host memory; retry, or lower `max_frames` |
| `server_restarted` | the server stopped while the job was queued or running — upload again |
| `internal` | anything else; `message` has the detail |

`result` of a successful `build_map`:

```json
{
  "map_id": "room",
  "num_images": 158, "num_points3D": 41230,
  "metric": true, "gravity_aligned": true,
  "build_time_s": 791.2,
  "room": {"status": "ok", "num_walls": 4, "num_corners": 4, "num_openings": 1, "best_opening_id": "o0"},
  "portal": {"source": "auto", "opening_id": "o0", "confidence": 0.78},
  "model": {"available": true, "vertices": 53169, "triangles": 99720, "area_m2": 35.1, "voxel_m": 0.03,
            "bbox_min": [-3.49, -1.69, -2.09], "bbox_max": [3.21, 1.13, 2.88], "images_used": 97, "bytes": 2153724,
            "created_utc": "2026-11-21T16:05:43Z"},
  "scan_quality": {"verdict": "rescan", "summary": "Scan the room again: ...", "issues": ["..."], "...": "section 14"},
  "warnings": []
}
```

`model` and `scan_quality` from server 0.8.0 (revision 7); `model.available`
is `false` when the model could not be made (a line in `warnings` says why) -
the map is valid without it.

A map whose room plan could not be computed is still a valid localisation map
(`state: "succeeded"`, `room.status: "unavailable"`, a line in `warnings`).

Polling: every 1–2 s. `GET /jobs/{id}` never waits for the build (the build
runs in a separate process). The last 20 jobs are kept (also across a server
restart, where unfinished ones become `failed` / `server_restarted`).
`/localize` keeps working during a build, but is slower (one GPU). The
uploaded recording of the newest job of each map is kept on the server
(`work/jobs/<job_id>/`), so a failed build can be examined.

---

## 4. Room plan

```
GET  /maps/{map_id}/room            -> {"map_id": "room", "room": Room}        frame "map"
POST /maps/{map_id}/room/rebuild    -> 202 {"job": Job}   (kind "room_plan"; optional multipart `mesh`)
```

`GET` always answers `200` for an existing map; a map without a plan returns
`"room": {"status": "unavailable", "reason": "..."}` with empty lists.

```json
{
  "version": 1,
  "status": "ok",
  "reason": null,
  "frame": "map",
  "up": [0, 1, 0],
  "sources": ["mono_depth", "sfm_points", "door_detector"],
  "created_utc": "2026-11-20T18:15:40Z",

  "floor":   {"level": -1.32, "point": [0.4, -1.32, -1.1], "normal": [0, 1, 0],
              "outline": [[x, y, z], "... counter-clockwise seen from above ..."], "confidence": 0.93},
  "ceiling": {"level": 1.31, "point": [0.4, 1.31, -1.1], "normal": [0, -1, 0], "confidence": 0.71},
  "height": 2.63,

  "walls": [
    {"id": "w0",
     "center": [x, y, z], "width": 3.84, "height": 2.63,
     "normal": [nx, 0, nz],
     "corners": [[bl], [br], [tr], [tl]],
     "pose": {"position": [x, y, z], "rotation_euler_deg": [0, 90, 0], "quaternion_xyzw": [0, 0.7071, 0, 0.7071]},
     "confidence": 0.88, "coverage": 0.64}
  ],

  "corners": [
    {"id": "c0", "walls": ["w0", "w1"],
     "bottom": [x, y, z], "top": [x, y, z],
     "angle_deg": 90.4, "confidence": 0.8}
  ],

  "openings": [
    {"id": "o0", "kind": "door", "wall_id": "w1", "state": "open",
     "center_bottom": [x, y, z], "center": [x, y, z], "width": 0.86, "height": 2.02,
     "normal": [nx, 0, nz],
     "corners": [[bl], [br], [tr], [tl]],
     "pose": {"position": [..center..], "rotation_euler_deg": [..], "quaternion_xyzw": [..]},
     "portal_pose": {"position": [..center_bottom..], "rotation_euler_deg": [..], "quaternion_xyzw": [..]},
     "confidence": 0.78,
     "evidence": {"geometry": 0.7, "detector": 0.85, "views": 6}}
  ],
  "best_opening_id": "o0",
  "thresholds": {"auto_portal_min_confidence": 0.5}
}
```

### Semantics

* Extra fields, informational: `openings[].height_measured` (false = the top
  of the opening was not seen and `height` is the default 2.0 m), `key_frames`
  (names of the map images the plan was computed from), `stats`.
  `sources` lists what went into the plan: `mono_depth` (depth network),
  `door_detector`, `sfm_points` (the map's 3D points), `mesh`.
* `status`: `ok` — floor and at least two walls; `partial` — something is
  missing (e.g. only the floor, or one wall), lists contain what was found;
  `unavailable` — nothing usable, `reason` says why (`"not computed"`,
  `"map is not metric"`, `"too few points"`, ...). A plan with zero openings is
  still `ok`: **"door not found" is `openings: []` and `best_opening_id: null`,
  never an invented position.**
* `frame`: `map` here, `arworld` when the plan comes inside `/localize`.
  `up` is the gravity direction's opposite in that frame — `[0, 1, 0]` for
  recording-built maps and always in `arworld`.
* `floor.level` / `ceiling.level`: coordinate along `up` (the Y value when
  `up` is +Y). `ceiling` and `height` are `null` when the ceiling was not seen.
  `floor.outline`: closed polygon on the floor through the wall bases (may be
  missing = `null` when walls do not form a closed loop).
* **Rectangles** (walls and openings) all use the same description:
  * `center`, `width` (horizontal extent), `height` (vertical extent), metres;
  * `normal`: unit, horizontal, pointing **into the scanned room**;
  * `corners`: bottom-left, bottom-right, top-right, top-left **as seen by
    someone standing in the room and facing the surface**;
  * `pose`: frame at `center` with local +X = to the right (bl → br), +Y = up,
    +Z = `normal`. A `ViroQuad` of `width` × `height` under a node with
    `position = pose.position`, `rotation = pose.rotation_euler_deg` lies
    exactly on the surface and faces the room.
* `walls[].coverage`: fraction of the rectangle that was actually observed as
  solid wall (the rest is furniture, openings or not seen).
  Walls are vertical planes; they are not forced to be perpendicular to each
  other.
* `corners`: vertical edges where two walls meet. `bottom` is on the floor,
  `top` on the ceiling (or at the top of the lower wall). `angle_deg` is the
  interior angle between the two walls.
* `openings`: door-sized openings in a wall.
  * `kind`: `door` (reaches the floor). Windows are not reported.
  * `state`: `open` (free space behind was observed), `closed` (a door leaf in
    the wall plane, found by the image detector only), `unknown`.
  * `center_bottom` is on the floor plane in the middle of the threshold.
  * `portal_pose` is the **doorway frame the app already uses**: origin on the
    floor in the middle of the threshold, +Y up, the opening in the local XY
    plane, local +Z pointing into the scanned room (where the user stands
    before walking in), the virtual room extends to −Z.
  * `confidence` 0..1. `evidence.geometry` / `evidence.detector` are the
    individual scores (`null` = that method did not see it), `views` = number
    of key frames supporting it. Rule of thumb: an open doorway seen from two
    places reaches 0.5 by geometry alone; a closed door needs the detector to
    be sure of it (score ≥ 0.5) in at least three key frames; both together
    give 0.85 and more. A single detection never reaches the automatic
    threshold.
  * Sorted by `confidence`, best first. `best_opening_id` is the first one if
    its confidence ≥ `thresholds.auto_portal_min_confidence`, else `null`.
* Ids (`w0`, `c0`, `o0`) are stable for one computed plan and change when the
  plan is rebuilt.

Sizes to expect: a handful of walls and corners, 0–3 openings; the whole
object is a few kilobytes.

---

## 5. The door (portal)

**Decision of 2026-11-21:** the door is placed **once by a staff member** and
saved on the server; a visitor's device only receives it. The doorway the
server finds by itself is a *suggestion* for the staff member, not a door.

**One door per room, whatever recognises the room (revision 4).** The door is
one record: its pose **in the room's frame**, its width and height, who placed
it and when. It does not depend on how a phone finds the room. Every way of
recognising the room answers one question only - *where is the room's frame in
this phone's AR world* (`T_arworld_from_room`) - and the app puts the door at

```
T_arworld_from_door = T_arworld_from_room x T_room_from_door        (T_room_from_door: position + quaternion_xyzw below)
```

* this server: `T_arworld_from_room` is `alignment.T_arworld_from_map` of
  `/localize` (section 6) - the room's frame **is** this server's map frame;
* an external service (ReactVision Advanced VPS): `T_arworld_from_room =
  T_arworld_from_service x T_service_from_map`, the second factor being the
  room's *bridge* (section 11).

Saving the door is the same sum backwards (door in the AR world → door in the
room's frame → this one record), so the staff screen is the same for both ways.

The room's frame has a name, **`frame_id`** (in the Door object, in `GET
/maps` and in the answer of `/localize`). It changes when the room is scanned
again on this server: door and bridge of the old frame are gone then. A client
that caches the door or the bridge keeps the `frame_id` next to it and throws
the cache away when the server reports another one.

The door is the anchor named `portal` of the room. Where the door stands is
resolved in this order:

1. **manual** — the door the staff placed by hand (`PUT /maps/{map_id}/anchors/portal`);
2. **selected** — a doorway of the room plan that the staff accepted (`PUT /maps/{map_id}/portal`);
3. **auto** — `room.best_opening_id`: found by the server, **not confirmed by anybody**;
4. **none** — no door. The server never falls back to "2 m in front of the camera".

```
GET    /maps/{map_id}/portal            -> Door (frame "map")
PUT    /maps/{map_id}/anchors/portal    the staff places the door by hand            -> source "manual"
PUT    /maps/{map_id}/portal            {"opening_id": "o0"}: the staff accepts the suggested doorway -> source "selected"
DELETE /maps/{map_id}/portal            remove the door, however it was set (the suggestion stays)
```

```json
{
  "map_id": "room", "frame": "map", "frame_id": "2026-11-21T09:31:07Z",
  "source": "manual",
  "confirmed": true,
  "position": [x, y, z], "rotation_euler_deg": [0, 90, 0], "quaternion_xyzw": [0, 0.7071, 0, 0.7071],
  "width": 0.9, "height": 2.05,
  "opening_id": null, "confidence": null,
  "updated_utc": "2026-11-21T09:40:00Z", "placed_by": "staff-phone",
  "suggested": {
    "source": "auto", "opening_id": "o0",
    "position": [..], "rotation_euler_deg": [..], "quaternion_xyzw": [..],
    "width": 0.86, "height": 2.02, "confidence": 0.78
  },
  "reason": null
}
```

* `source`: `manual` | `selected` | `auto` | `none`.
* **`confirmed`**: `true` for `manual` and `selected` (a person decided),
  `false` for `auto` and `none`. **A visitor's app shows the door only when
  `confirmed` is true**; otherwise it tells the visitor to ask the staff.
* The pose is the doorway frame of the app: origin on the floor in the middle
  of the threshold, +Y up, +Z into the scanned room.
* `width` / `height`: metres. For `manual` they are what the staff sent
  (`null` if the client sent none - then use the app's default 0.9 x 2.0);
  for `selected` / `auto` they are measured from the opening.
* `placed_by`: the `X-Device-Id` of the request that saved or accepted the door; `updated_utc`: when.
* **The latest decision of the staff wins**: accepting a doorway removes a
  door placed by hand before, and a door placed by hand afterwards takes over
  again. (`DELETE /maps/{map_id}/anchors/portal` and `PUT ... {"opening_id": null}`
  from earlier revisions still work and undo only their own kind.)
* Capabilities: `staff_door` = everything in this section; **`door_size`** =
  the server stores and returns `width` / `height` of a door placed by hand
  (hide those inputs on a server without it).
* **`suggested`**: the doorway the server found by itself (`selected` or
  `auto`), or `null`. It is present next to a staff door too, so the staff
  screen can offer "use the doorway that was found". With `source` `auto` /
  `selected` it repeats the door itself.
* `source: "none"`: `position` and rotations are `null`, `reason` explains
  (`"no door opening was found in this room"`, `"the map has no room plan"`).

### Saving the staff's door

`PUT /maps/{map_id}/anchors/portal` with a JSON body; it takes the optional
`"width"`, `"height"` (metres, 0.3-6) and `"note"`.

**(a) As placed in the running AR session** - the normal case:

```json
{"ar_pose": {"position": [x, y, z], "rotation": [0, yaw, 0]},
 "session_id": "<the AR session id>", "width": 0.9, "height": 2.05}
```

`ar_pose` is the door in the phone's AR world (`rotation` = ViroReact Euler
degrees, or `quaternion_xyzw`). The server needs to know how that AR world
lies in the map:

* **In the AR session that recorded the room** (the upload carried the same
  `session_id`, section 2) **nothing else is needed**: that AR world *is* the
  map frame. The staff member scans, waits for the build and places the door
  without restarting the app and without a `/localize`.
  Do **not** reuse that `session_id` after the AR session was restarted
  (app start, tracking reset): the door would be saved in the wrong place.
  This shortcut needs a metric map (always the case for a recording with poses).
* **In any other AR session** (the app was restarted, another phone): call
  `/localize` with this `session_id` until `alignment.status == "ok"`, then
  send the `PUT`. Without an accepted alignment the answer is `422` and says so.
* Instead of `session_id` the body may carry the alignment itself:
  `"T_arworld_from_map": [[4x4]]` (v1, unchanged).

**(b) In map coordinates** (v1, unchanged): `{"position": [..], "quaternion_xyzw": [..]}`.

The answer is the stored anchor plus

```json
{"alignment_used": "recording_session", "portal": { "...": "the Door object above" }}
```

`alignment_used`: `recording_session` | `session_alignment` | `matrix` |
`map` - which of the ways above placed it. Show the staff member
the result (`portal`) in AR right away; it is exactly what visitors will get.

### Accepting the suggested doorway

```
PUT /maps/{map_id}/portal      {"opening_id": "o0"}      -> the Door object, source "selected"
```

The doorway `suggested.opening_id` of the room plan becomes the door, with the
place and size the server measured (`404` if the plan has no such opening).
Nothing about the AR session is needed for this call.

A new scan of the room (`replace=true`) **removes the door**: it stood in the
frame of the old scan (`frame_id` changes). The room's `label` and its place
at an external service (`vps.provider`, `location_id`, `note`) are kept; the
bridge to that service is dropped with the door (section 11). Place the door
again after the build.

---

## 6. `/localize` additions

New optional form field:

| Field | Type | Meaning |
|---|---|---|
| `include_room` | bool (default `true`) | add the room plan in AR-world coordinates to the alignment |
| `map_id` | text, **now optional** | leave it out (or send `auto`) and the server finds the room itself - section 12 |
| `wifi` | JSON text | the Wi-Fi networks the phone sees; only orders the candidate rooms - section 12 |
| `max_rooms` | int (default 3, at most 6) | without `map_id`: how many rooms are tried |
| `only_with_door` | bool (default `false`) | without `map_id`: only rooms whose door a staff member placed (what a visitor wants) |
| `all_frames` | bool (default `false`) | a clip: localise every picked frame, also after a good one. For measurements; the app does not send it |

The answer always carries `"room_choice"` (section 12), `"frame_id"` and
`"load"` (section 13: how long the request stood in line, and when to send the
next one).

**A clip is answered at its first good frame** (server 0.8.0). The picked
frames of a clip are localised in their order; as soon as one is `good`, the
rest is left out. In a clip that is recognised nearly every frame is, so the
others only cost time. `frames[]` lists the frames that were localised,
`load.frames_used` counts them and `load.stopped_early` says whether frames
were left out. A clip without a good frame is localised in full, as before.
One exception: for a map without scale a clip that brings its `session.jsonl`
is always localised in full, because that scale comes from frames taken apart.

**Only good frames place the door** (server 0.8.0). In the first run on a
phone the `good` frames put the door within 0-11 cm of each other, the `weak`
ones 1.6-2.4 m off. A `weak` frame is still reported as before (`success:
true`, `quality: "weak"`, its pose, its entry in `frames[]`), but it is no
observation of the alignment: it is not added to the session and never places
or moves a door. What the app sees after a request without a good frame:

* the session has good frames from earlier requests: `alignment` is the one
  from those frames, unchanged (`session.num_observations` did not grow);
* no good frame yet, or no `session_id`: no alignment and no door -

```json
"alignment": {"status": "failed", "reason_code": "weak_only",
              "reason": "only weak localisations so far: a door placed from them can stand metres off, ...",
              "T_arworld_from_map": null, "observations_total": 0, "thresholds": {"...": "..."}}
```

  There is no `portal` and no `anchors`. Keep the door hidden, tell the user
  to point the phone at furniture or walls at eye height, and send the next
  clip. `reason_code` is present only in this case; a clip in which nothing
  was recognised fails as before (`reason` without `reason_code`).

`alignment.from_weak_localization_only` is gone: it could only be `false`
now. A session without a good frame has no alignment, so
`PUT /maps/{map_id}/anchors/{name}` and `POST /maps/{map_id}/vps/bridge` with
its `session_id` answer `422`, as for a session that never localised.
`POST /align` uses what the client sends: send it only poses of `good` frames.

With a `session_id` and a usable alignment the answer also carries
`"door_stability"` (otherwise `null`) - numbers for a report, nothing the app
has to act on:

```json
"door_stability": {"point": "door", "attempt": 4, "position": [1.21, 0.0, -2.48],
                   "shift_from_previous_m": 0.012, "shift_from_median_m": 0.008,
                   "spread_m": 0.021, "spread_max_m": 0.047}
```

Every request of a session gives a new alignment, so the door is put anew each
time. `position` is where it stands now in the phone's AR world;
`shift_from_previous_m` how far that is from the previous request of the same
session (what a person sees as the door jumping); `shift_from_median_m` and
`spread_m` / `spread_max_m` (root mean square / largest) are distances from
the middle position of all the session's attempts. `point` is `door`, or
`map_origin` while the room has no door. A new door, a re-scan of the room or
a new AR session starts a new series (`attempt` 1, the shifts `null`). A
request without a good frame leaves the door where it stood: it counts as an
attempt with a shift of 0 (or gives `null` while the session has no alignment).

When the alignment is complete (`alignment.status == "ok"`), `alignment` gains:

```json
"alignment": {
  "status": "ok", "T_arworld_from_map": [[...]], "...": "v1 fields unchanged",
  "anchors": {
    "portal": {"position": [..], "rotation_euler_deg": [..], "quaternion_xyzw": [..]}
  },
  "portal": {
    "frame": "arworld", "source": "manual", "confirmed": true,
    "position": [..], "rotation_euler_deg": [..], "quaternion_xyzw": [..],
    "width": 0.9, "height": 2.05, "opening_id": null, "confidence": null,
    "updated_utc": "...", "placed_by": "staff-phone",
    "suggested": {"source": "auto", "opening_id": "o0", "position": [..], "...": "in the AR world too"},
    "reason": null
  },
  "room": { "...": "Room object of section 4 with frame = arworld" }
}
```

* `alignment.anchors.portal` is filled from the resolved portal (manual,
  selected or auto), so a v1 client that reads `anchors.portal` gets the
  automatic doorway without any change. With `source: "none"` the key
  `anchors.portal` is absent, exactly as in v1 when no anchor was stored.
* **`alignment.T_arworld_from_map` is the answer of this server to "where is
  the room"** (4x4, `p_arworld = T x p_map`; v1, unchanged). An app with the
  common door layer of section 5 reads this matrix and the door record
  (`GET /maps/{map_id}/portal`, or `alignment.portal` for source, size and
  `confirmed`) and places the door itself. The top level of the answer carries
  `"frame_id"` - the frame the matrix refers to.
* `alignment.portal` is always present when `status == "ok"`; it is the Door
  object of section 5 in AR-world coordinates (`suggested` included) - the same
  door already multiplied out, **kept for clients that do not do the sum
  themselves**. Check `portal.source != "none"` before using the pose, and in
  visitor mode `portal.confirmed`. Its `frame` is `"arworld"`; its `frame_id`
  still names the room's frame the record belongs to.
* `alignment.room` is `null` when `include_room=false`, when the map has no
  plan, or when the alignment is not complete.
* All positions are transformed with `T_arworld_from_map`; lengths (`width`,
  `height`, `level`) are multiplied by the alignment scale (1 for metric
  maps).
* The same two fields are added to `POST /align` and `GET /sessions/{id}`.

`GET /maps` and `GET /maps/{map_id}` additionally report
`"room_status": "ok|partial|unavailable"`, `"portal_source": "manual|selected|auto|none"`,
`"portal_confirmed": bool`, `"portal_size": [width, height] | null`,
`"gravity_aligned": bool`, `"label"`, `"frame_id"` (section 5), `"vps"` and
`"recognition"` (section 11).

---

## 7. Client flows

**Staff: set a room up (once per room)**

1. Start an AR session; make up a `session_id` for it.
2. Record `video.mp4` + `session.jsonl` (+ mesh snapshot if available).
3. `POST /maps/{map_id}/recording` with `label` and that `session_id` → keep `job.job_id`.
4. Every 1–2 s `GET /jobs/{job_id}`: show `progress` (percent), `stage_index`
   / `stage_count` and `stage`. Stop on `succeeded` / `failed` / `cancelled`.
   **Keep the AR session alive meanwhile** (do not leave the AR screen).
5. On success: `GET /maps/{map_id}/room` (draw it: same AR session, so map
   coordinates are AR-world coordinates) and `GET /maps/{map_id}/portal`.
   If `suggested` is not null, offer it ("use the doorway that was found").
6. The staff member puts the door where it should stand, adjusts it, and
   saves: `PUT /maps/{map_id}/anchors/portal`, form (a) with the same
   `session_id` - or accepts the suggestion with `PUT /maps/{map_id}/portal`.
   Show the returned door.
7. Later changes: the same `PUT` moves the door ("place again"; in a new AR
   session after one accepted `/localize`), `DELETE /maps/{map_id}/portal`
   removes it, `PATCH /maps/{map_id}` renames the room, `DELETE /maps/{map_id}`
   removes the room (section 10).
8. Optionally leave the Wi-Fi networks seen in the room with it: field `wifi`
   of the upload in step 3, or `PUT /maps/{map_id}/wifi` later (section 12).
9. Only when the room is also registered at an external service: measure the
   bridge once (section 11), in the same AR session or any later one.

**Visitor: nothing on the device but the app**

1. `GET /maps`: the rooms. Offer (or pick) those with `portal_confirmed == true`.
   With several rooms the visitor does not have to choose: leave `map_id` out
   in step 3 (with `only_with_door=true`, and `wifi` if the phone may read the
   networks) and take the room from the answer (section 12).
2. Optionally `GET /maps/{map_id}/room` and `GET /maps/{map_id}/portal` (plan
   and door in map coordinates; not needed for step 3).
3. `POST /localize` with frames or a clip + AR poses as in v1, with a
   `session_id` of this AR session.
4. When `alignment.status == "ok"`:
   * `alignment.portal.confirmed` → show the door: `alignment.T_arworld_from_map`
     x the door record (section 5), or the ready `alignment.portal`
     (`position`, rotation, `width`, `height`) - both in this phone's AR world;
   * draw `alignment.room` if wanted (walls from `corners`, room corners from
     `corners[].bottom`/`top`, openings from `openings[].corners`).
5. `portal.confirmed == false` (no door, or only a suggestion) → "ask a staff
   member". A visitor never places or moves the door.

A visitor whose app recognises the room through an external service does
steps 1-2 here (the door record and the bridge come from this server), gets
`T_arworld_from_service` from the service, and places the same door (section
11). Steps 3-4 are not needed then.

Both modes send `X-Device-Role` (section 9.1).

---

## 8. Implementation status

| Part | State | Verified how |
|---|---|---|
| `capabilities`, `api_revision`, `jobs` in `/health` | done | tests |
| `POST /maps/{id}/recording`, `/jobs`, cancel, queue, restart handling | done | tests with a stub builder; one real build through the running server from a synthetic recording in the ViroReact format ([Maps and room plans](maps.md)) |
| Room plan: floor, ceiling, walls, corners | done | synthetic rooms (exact ground truth); public TUM sequence against its Kinect depth |
| Openings: geometry (open doorways) | done | synthetic rooms only |
| Openings: image detector (closed doors) | done | synthetic boxes in tests; the real detector only looked at on TUM frames (no door ground truth there) |
| `mesh` input | OBJ/PLY reader done, tested on hand-made files | waits for [`app/docs/capture-format.md`](https://github.com/BRANDAY/markerless-ar-vr-portal/blob/main/app/docs/capture-format.md) of the app's repository and a real snapshot |
| `/maps/{id}/portal`, `/localize` / `/align` / `/sessions` additions | done | tests |
| Staff door with size, `confirmed` / `suggested`, saving in the recording's session, `X-Device-Role`, rename / delete a room (sections 5, 10) | done (server 0.4.0) | `tests/test_staff_door.py`; a run of `scripts/simulate_phone.py` as staff device and as visitor device against the running server. Not with a phone |
| One door for every way: `frame_id`, the room's place at an external service, the bridge (`PATCH ... vps.bridge`, `POST /maps/{id}/vps/bridge`), dropped on a new scan (section 11) | done (server 0.5.0) | `tests/test_service_bridge.py` (made-up service frame with known truth); `scripts/simulate_phone.py --vps-bridge` in the recording's session and in a later one. **No real answer of the service has been seen**: its frame conventions are an assumption |
| Which room: Wi-Fi networks left with a room, `/localize` without `map_id`, `room_choice`, `POST /maps/candidates` (section 12) | done (server 0.6.0) | `tests/test_wifi_hint.py`, `tests/test_wifi_rooms.py`; `scripts/simulate_phone.py` against the running server (five rooms, two of them with a staff door): with the made-up networks the right room was tried first and found, 0.75 s for the search; without them the picture led to the other scan of the same real room. **Never with a real phone or real networks** |
| Several phones at once: line in arrival order, fewer frames under load, `load`, `/health` `localize`; keeping what the phones send (section 13) | done (server 0.7.0) | `tests/test_several_phones.py`, `tests/test_archive.py`; five simulated phones at once against the running server, also during a build. **Not with real phones** |
| Section 9: device headers, `POST /devices/{id}/log`, `GET /devices`, log read-back, `/ui` | done (server 0.3.0) | tests; a run of `scripts/simulate_phone.py` against the running server. No log from the real app has been received yet |

**Not verified: anything on a real room recorded with the phone.** No such
recording exists yet. In particular unknown: how well the depth network and
the door detector behave in the owner's room, and whether ARCore poses are good
enough over a whole scan.

## 9. Devices and device log

**Status: implemented in server 0.3.0 (2026-11-20) exactly as drafted**; the
only sender so far is `scripts/simulate_phone.py`, which is also the reference
client for this section. Purpose: the server's monitoring panel (`/ui`, opened on
the PC) shows which phones are connected, what each of them is doing and where
the usage scenario currently stands. The capability name is `device_log`
(check `capabilities` in `/health`; on a server without it the calls below
answer `404` - stop sending for that server).

### 9.1 Identify the device on every request

Send these HTTP headers with **every** request to the server (`/health`
polls, uploads, job polling, `/localize`, ...). All optional, all ASCII:

| Header | Value |
|---|---|
| `X-Device-Id` | stable id of this installation: letters, digits, `_`, `-`, `.` (1-64). The same value the app already sends as `device_id` to `/localize` |
| `X-Device-Name` | human-readable name for the panel, e.g. `Xiaomi 14 Ultra` (max 64; non-ASCII characters percent-encoded as in a URL) |
| `X-Session-Id` | id of the current app run (new value on every app start), same character rule as `X-Device-Id` |
| `X-App-Version` | app version / build, max 32 |
| `X-Device-Role` | `staff` or `visitor`: the mode the app is in (server 0.4.0). Shown in the panel; for a visitor the panel's strip has no scan and build steps. **Not a permission**: the server does not check it (see section 10) |

Without `X-Device-Id` the server still lists the client, by its IP address,
as an unnamed device. The server measures and shows "last seen" and its own
handling time per request from these requests; nothing else is needed for the
"connected / lost" state (a device is *online* while its last request is less
than 10 s old, so keep the existing `/health` poll at 5 s or faster while the
app is in the foreground).

### 9.2 Send the device log

```
POST /devices/{device_id}/log          application/json          -> 200
```

```json
{
  "session_id": "run-7f3a",
  "device_name": "Xiaomi 14 Ultra",
  "app_version": "0.3.0 (12)",
  "sent_at_ms": 1763662000123,
  "rtt_ms": 14,
  "state": {
    "step": "scanning",
    "tracking": "NORMAL",
    "map_id": "room",
    "detail": "recording 00:42"
  },
  "events": [
    {"seq": 41, "t_ms": 1763661998400, "level": "info",  "type": "tracking", "message": "tracking NORMAL"},
    {"seq": 42, "t_ms": 1763661999000, "level": "info",  "type": "scan",     "message": "recording started", "data": {"map_id": "room"}},
    {"seq": 43, "t_ms": 1763662000050, "level": "error", "type": "upload",   "message": "upload failed: timeout", "data": {"attempt": 2}}
  ]
}
```

| Field | Required | Meaning |
|---|---|---|
| `session_id` | yes | id of the app run, as in `X-Session-Id`. `seq` restarts with a new session |
| `device_name`, `app_version` | no | same as the headers; either place is fine |
| `sent_at_ms` | yes | device clock when the batch was sent, Unix epoch **milliseconds**. The server uses it to translate the device times of the events into its own clock |
| `rtt_ms` | no | the round-trip time the app last measured to this server (e.g. of the last `/health` poll), shown as "latency" |
| `state` | no | current snapshot, replaces the previous one. `step` is one of the values below; `tracking` is the AR tracking state as text; `map_id` the map being scanned or used; `detail` one free line (max 200). Other keys are kept and shown as they are (keep it small) |
| `events` | yes (may be `[]`) | new log entries, oldest first, at most 200 per request |
| `events[].seq` | yes | integer, increasing by one per event within a session. Used to drop duplicates when a batch is retried: the server ignores every `seq` it already has for this session |
| `events[].t_ms` | yes | device clock when the event happened, Unix epoch milliseconds |
| `events[].level` | no (`info`) | `debug` \| `info` \| `warn` \| `error` |
| `events[].type` | no (`app`) | short category, see the list below (unknown values are accepted and shown) |
| `events[].message` | yes | one line of text, max 500 characters (longer is cut) |
| `events[].data` | no | small JSON object with details, max 4 kB serialised (larger is dropped, the event is kept) |

Response:

```json
{"accepted": 3, "duplicates": 0, "last_seq": 43, "server_time_ms": 1763662000140}
```

`last_seq` is the highest `seq` the server holds for this session; after a
`200` the app may forget every event up to it. Errors: `413` (body over
256 kB or more than 200 events), `422` (bad `device_id` / missing `session_id`
/ `events` not a list; single malformed events are skipped and counted in
`"skipped"`, they do not fail the batch).

**`state.step`** - where this device is in the scenario (drives the "usage
flow" strip of the panel):

| `step` | Meaning |
|---|---|
| `connecting` | looking for / connecting to the server |
| `connected` | server found, nothing started yet |
| `scanning` | recording the room |
| `uploading` | sending the recording |
| `building` | waiting for the map build (the server knows the progress itself) |
| `ready` | a map with a room plan is available, not localised yet |
| `localizing` | sending frames to `/localize`, no accepted alignment yet |
| `portal_placed` | alignment accepted, the doorway is shown in AR |
| `inside` | the user is on the virtual side of the portal |
| `error` | something the user has to act on; say what in `detail` |

**`events[].type`** - recommended values: `app` (start, foreground/background,
permissions), `connect` (server search and connection), `tracking` (AR tracking
state changes and reasons), `scan` (recording start / stop / what was saved),
`upload`, `job` (what the app saw of the build), `localize` (request sent,
answer used or rejected and why), `portal` (placed, moved, entered, left),
`error` (anything unexpected, with the text of the exception).

**Client rules**

* Batch: send when 20 events are waiting or every 2 s, whichever comes first,
  and at once for `error` events. With no new events send a batch with
  `events: []` every 5 s while in the foreground so that `state` and `rtt_ms`
  stay current (this can replace one `/health` poll).
* Never block the UI or the AR session on it; timeout 3 s. On failure keep the
  events (at most 500, drop the oldest) and retry with the next batch; the
  `seq` numbers make the retry safe.
* Log what a person debugging from the PC would want to read; no camera
  images, no personal data. Do not log every frame: tracking *changes*, not
  tracking per frame.

### 9.3 What the server keeps

The last 2,000 events per device in memory, and every accepted event appended
to `work/device-logs/<device_id>.jsonl` on the PC. Devices and their logs
survive in memory until the server restarts; the files stay.

### 9.4 Reading it back (used by the panel; open to any client)

```
GET    /devices                                   -> {"devices": [Device, ...]}
GET    /devices/{device_id}/log?after=<id>&limit= -> {"events": [...], "last_id": 1234}
DELETE /devices/{device_id}                       -> forget the device (memory only)
GET    /ui                                        -> the monitoring panel (HTML, works offline)
```

`Device`: `{"device_id", "name", "address", "app_version", "session_id",
"online": bool, "last_seen_utc", "last_seen_age_s", "first_seen_utc",
"requests": n, "last_request": "GET /health", "server_ms": 3.1, "rtt_ms": 14,
"clock_offset_ms": -210, "state": {...}, "errors": n}`.

Log entries as returned: the fields of 9.2 plus `id` (server-wide increasing
number, use it as `after`), `device_id`, `session_id` and `server_time_ms`
(the event time translated to the server clock).

The panel's own data feed (`/monitor/...`) is internal and may change without
notice; do not build the app on it.

## 10. Rooms: rename, delete

Capability `rooms_admin` (server 0.4.0). A room is a map; its id never changes,
its name is the `label`.

```
PATCH  /maps/{map_id}     {"label": "Exhibition 2"}      -> the room, as GET /maps/{map_id}
DELETE /maps/{map_id}                                    -> {"deleted": "hall", "kept_as": ".trash/hall-20261121-094000"}
```

* `label`: text of at most 80 characters, or `null` to remove the name.
  `PATCH` accepts only `label` and `vps` (section 11); anything else → `422`.
* `DELETE` unloads the room and moves its folder into `.trash` inside the
  maps folder - nothing is erased, and whoever runs the server can put it back
  by moving the folder and calling `POST /maps/reload`. Alignment sessions of
  that room are dropped. `409` while a build for this room is queued or
  running (cancel it first), `404` for an unknown room. The id is free again
  afterwards.
* Deleting only the door: `DELETE /maps/{map_id}/portal` (section 5).

**No access control today.** The server has no login: any device in the
network can call every endpoint, these included. The staff PIN is created and
checked on the device only, so on their own phone anybody can make themselves
staff, and another program in the network needs no PIN at all.

**Planned, not built (waits for a go-ahead): the staff PIN on the server.**
Outline, so that the app can be prepared for it:

* the server keeps one staff PIN (only a salted hash of it, in its work
  folder, never in the repository); it is set on the PC that runs the server
  (command line or the panel), not from a phone;
* `POST /staff/login {"pin": "..."}` → `{"staff_token": "...", "expires_utc": "..."}`;
  a few wrong attempts in a row lock the login for a while;
* the app sends `X-Staff-Token` with the requests that change something:
  recording upload, the door calls of section 5, `PATCH` / `DELETE` of a room,
  room-plan rebuild. Without a valid token those answer `401`; everything a
  visitor needs (`/health`, `GET /maps...`, `/localize`, device log) stays open;
* announced as capability `staff_auth`; a server without it behaves as today.

The traffic is plain HTTP in the local network, so this keeps honest users in
their role; it is not protection against someone who listens on the Wi-Fi.

---

## 11. A second way to recognise the room: place at an external service and the bridge

Capability `service_bridge` (revision 4, server 0.5.0). The app can recognise
the room through ReactVision's Advanced VPS (or another service) instead of
this server's `/localize`. The door stays **the one record of section 5**. For
the other way the room stores two things, and this server hands them to every
device; it never talks to the service itself:

1. **the place** - which location of the service this room is (`location_id`);
2. **the bridge** - how the service's map lies in the room's frame.

```
p_room = T_map_from_service x p_service          (the room's frame is this server's map frame)

T_arworld_from_room = T_arworld_from_service x T_service_from_map
T_arworld_from_door = T_arworld_from_room x T_room_from_door            (section 5)
```

`T_arworld_from_service` is what the app gets from the service while it tracks
(for ReactVision: the pose it reports for the phone in the service's map,
combined with the phone's own AR pose - see "A sample" below). Nothing about
the door is stored per service: **moving the door moves it for both ways**.
For this server itself the bridge is the identity and is not stored.

### What the room carries

`GET /maps`, `GET /maps/{map_id}`:

```json
{
  "map_id": "hall", "frame_id": "2026-11-21T09:31:07Z",
  "recognition": ["self-hosted", "reactvision"],
  "vps": {
    "provider": "reactvision",
    "location_id": "<the service's location id>",
    "note": "scanned 2026-11-22",
    "updated_utc": "2026-11-22T10:05:00Z",
    "bridge": {
      "T_map_from_service": [[4x4]],
      "T_service_from_map": [[4x4]],
      "scale": 1.0,
      "frame_id": "2026-11-21T09:31:07Z", "valid": true,
      "method": "dual_localization",
      "samples": 10, "samples_total": 12,
      "position_error_m": 0.031, "rotation_error_deg": 0.4,
      "position_spread_m": 0.024, "rotation_spread_deg": 0.4,
      "alignment_used": "session_alignment", "alignment_position_rms_m": 0.019, "alignment_frames": 9,
      "compared_at": "door", "warnings": ["measured through this session's own alignment with the room (9 frames): ..."],
      "measured_utc": "2026-11-22T10:05:00Z", "measured_by": "staff-phone"
    }
  }
}
```

* `vps` is `null` when the room has no place at a service; `vps.bridge` is
  `null` while the place is known and the bridge is not measured (or was
  dropped - then `vps.bridge_dropped` says why: `{"reason": "room_rescanned" |
  "scale_changed", "utc": "..."}`).
* **`recognition`**: the ways this room can be recognised right now, in the
  app's provider ids. `"self-hosted"` is always there; the service's `provider`
  is listed only with a valid bridge. The app takes the way set in its
  settings and falls back to another one of the list.
* `T_map_from_service` and its inverse `T_service_from_map` (given so that
  nobody has to invert): 4x4, metres, same conventions as everywhere here.
  `scale` is 1 for rooms built from a phone recording.
* **The estimate of the error**: `position_error_m` (at the place named by
  `compared_at`: the door, or the map origin when the room has no door yet) and
  `rotation_error_deg`. For a bridge measured by the server it is the spread
  of the samples combined with the rms of this server's own alignment in that
  session; `null` when only one sample was sent. **This error adds to the
  service's own error** for every visitor who comes in through the service.
* **The estimate is a lower bound.** It shows how well the samples agree, not
  how right they are together: an error of this server's own alignment in the
  measuring session is shared by all samples and goes into the bridge
  unseen. `warnings` says so in words (show them to the staff). In the
  simulator (made-up service, known truth) a bridge measured in a *later*
  session through one clip's alignment was estimated at 2.8 cm and was really
  11 cm off at the door; measured in the recording's own session it was
  estimated at 2.1 cm and was 1.1 cm off. **Measure the bridge in the AR session that recorded
  the room** (`alignment_used: "recording_session"`), right after the build,
  like the door: there the AR world is the room's frame and this error does
  not exist. In any other session localise with several clips from different
  places first.
* `valid`: the bridge was measured for the room's current frame.
* `measured_utc`, `measured_by`: when and by which device (`X-Device-Id`).

### Setting the place

```
PATCH /maps/{map_id}
{"vps": {"provider": "reactvision", "location_id": "<id>", "note": "scanned 2026-11-22"}}
```

* `location_id` (required, 1-128 characters): what the app passes to the
  service to start tracking that place. `provider` defaults to
  `"reactvision"`; `note` is free text (max 200). `{"vps": null}` removes the
  entry with its bridge.
* Unknown fields → `422`, so that a key never ends up here by mistake.
  **`vps.door` of revision 3 is refused** (`422`): it was a second copy of the
  door.
* A `PATCH` without `bridge` keeps a measured bridge as long as `provider`
  and `location_id` stay the same; another place drops it.

### Measuring the bridge

Recommended (**way A**): the staff phone is located **both ways in one AR
session** and sends what the service said; the server does the sum, averages
and estimates the error.

```
POST /maps/{map_id}/vps/bridge
{
  "session_id": "<this AR session>",
  "location_id": "<id>",                     // needed only when the room has no place yet
  "samples": [
    {"T_arworld_from_service": [[4x4]]},
    {"camera_in_arworld": {"position": [..], "quaternion_xyzw": [..]},
     "camera_in_service": {"position": [..], "quaternion_xyzw": [..]}}
  ]
}
-> {"map_id": "hall", "frame_id": "...", "vps": { ...as above... }}
```

* **`session_id`**: the server uses its own alignment of that session, exactly
  as for the door (section 5): in the AR session that recorded the room nothing
  else is needed; in any other session `/localize` must have reached
  `alignment.status == "ok"` first, otherwise `422`. Instead, the body may
  carry `"T_arworld_from_map": [[4x4]]`.
* **A sample** is one moment at which the service tracked. Either
  `T_arworld_from_service` (if the app already has it), or the same camera
  seen by both at that moment: `camera_in_arworld` (the AR camera pose) and
  `camera_in_service` (the pose the service reports). Each pose is a 4x4 or
  `position` + `quaternion_xyzw`. The camera's own axes cancel out; they only
  have to be the same in both poses of a sample. 1-200 samples.
* Send **several samples from different places in the room** (five or more,
  a few seconds apart, while both ways track well). The server leaves out
  samples that lie more than 0.25 m or 10° from the rest (`samples` of
  `samples_total` were used) and refuses with `422` when fewer than half
  agree. With one sample the bridge is stored and its error is `null`.
* The answer is the stored entry. Show the staff member the error; a bridge
  with `position_error_m` above about 0.1 m is worth measuring again.

**Way B** - the app (or a tool) works the bridge out by itself and stores it:

```
PATCH /maps/{map_id}
{"vps": {"location_id": "<id>",
         "bridge": {"T_map_from_service": [[4x4]],          // or {"position": [..], "quaternion_xyzw": [..]}
                    "position_error_m": 0.04, "rotation_error_deg": 0.8, "samples": 12,
                    "measured_utc": "2026-11-22T10:05:00Z", "method": "from_recording"}}}
```

Only `T_map_from_service` is required; `method` defaults to `"client"`,
`measured_utc` to now. `"bridge": null` removes the bridge and keeps the place.
This is also the form for a bridge computed from the staff's recording, should
the service turn out to return camera poses per frame (not established).

### When the room is scanned again

* **On this server** (`POST /maps/{id}/recording` with `replace=true`): the
  room's frame is new (`frame_id` changes). The door is removed and **the
  bridge is dropped**; `label`, `provider`, `location_id` and `note` stay,
  `vps.bridge_dropped.reason` is `"room_rescanned"`, and the service is no
  longer in `recognition`. After the build the staff places the door and
  measures the bridge again (both work in the new recording's own session
  without `/localize`).
* **At the service** (the location is scanned again there): this server
  cannot notice it, and whether the service keeps its frame then is **not
  established**. Treat it as changed: measure the bridge again
  (`POST .../vps/bridge` replaces the old one). `measured_utc` tells how old
  the stored bridge is.
* `PUT /maps/{id}/scale` (v1, maps without metric scale) drops the bridge too
  (`"scale_changed"`).

Not built, possible later: after a new scan on this server, carrying the door
over through the service (old door → service's frame → new room frame) and
offering it to the staff for confirmation instead of placing it from scratch.

### What is not established

* **The frame conventions of the service.** Its documentation does not say
  where the origin of a location's map is or how its axes are defined. The
  bridge does not need to know: whatever the frame is, it is measured as a
  whole. But `camera_in_service` must be the pose of the *same* camera frame
  as `camera_in_arworld` - check this once on the phone (a wrong convention
  shows as a `rotation_spread_deg` of tens of degrees, or as a `422`
  "samples disagree").
* The error of a real bridge, and whether both ways can track in one build of
  the app at the same moment. Tests and the simulator use a made-up service
  frame with known truth.
* The door record lives on this server, so this server is needed in the
  service mode too, at least to hand out door and bridge.

**Not built: handing out keys for the scan upload.** Sending a scan to the
service from the app (`uploadScanRecording`) needs a short-lived *user token*
(`rv_ut_...`, one hour) that a backend creates with the account's *secret key*
(`rv_secret_...`); the secret key must never be in the app or in this public
repository. When the owner has an account, this server would get:

1. the secret key and project id from a file outside the repository (or
   environment variables), never returned by any endpoint;
2. one endpoint, e.g. `POST /vps/user-token`, that asks the service for a user
   token and returns it with its expiry - the app's `fetchToken` calls it;
3. a check that the caller is staff (see "No access control" above) - without
   it anyone in the network could spend the account's paid scan minutes.

Until then the staff can scan with the service's own StudioGo app and type the
resulting `location_id` in.

---

## 12. Which room: Wi-Fi as a hint, the picture decides

Capability `wifi_hint` (revision 5, server 0.6.0).

**Owner's decision (2026-11-21):** Wi-Fi tells only *in which room* a phone
probably is - nothing more. Where the phone stands, and with it where the
door is, comes from the picture, as before. So the networks never enter the
pose; they only decide **in which order candidate rooms are tried**, and
everything works without them.

### The staff phone leaves the networks with the room

Either with the recording - form field of `POST /maps/{map_id}/recording`:

| Field | Type | Meaning |
|---|---|---|
| `wifi` | JSON text | `[{"bssid": "aa:bb:cc:dd:ee:ff", "rssi": -52}, ...]` - the networks visible while scanning |

or at any time later:

```
PUT    /maps/{map_id}/wifi     {"networks": [{"bssid": "aa:bb:cc:dd:ee:ff", "rssi": -52}, ...], "replace": false}
DELETE /maps/{map_id}/wifi
-> {"map_id": "hall", "wifi": {"networks": 7, "scans": 2, "updated_utc": "..."}}
```

* `bssid`: the access point's address, six pairs of hex digits (`:` or `-`
  between them or nothing). `rssi`: signal strength in dBm (-130..0),
  optional but worth sending - it is what tells neighbouring rooms apart. An
  entry may also be just the address as text. At most 200 per request.
* **No passwords, and no network names**: `ssid` and any other field of an
  entry are ignored and not stored (names are not needed for the comparison
  and may be personal). `02:00:00:00:00:00` - what Android reports when it
  hides the address - is skipped.
* Several `PUT`s add up: per network the strongest signal seen is kept, at
  most 64 networks per room. `"replace": true` starts over. A good list comes
  from two or three looks at different places of the room.
* **The addresses are never returned** by any endpoint. `GET /maps` and
  `GET /maps/{id}` report only `"wifi": {"networks": n, "scans": k,
  "updated_utc": ...}` (`null` when nothing is known). They live in the room's
  folder on the PC that runs the server.
* A new scan of the room keeps the list (the room did not move) unless the new
  upload brings its own.

### `/localize` finds the room

Send `/localize` **without `map_id`** (or with `map_id=auto`):

1. If the request's `session_id` already has an accepted observation, the
   server stays in that session's room (`mode: "session"`); a phone does not
   change rooms inside one AR session without the app noticing.
2. Otherwise the candidates are all rooms (with `only_with_door=true`: those
   with a staff door). One candidate → that one (`mode: "only_room"`).
3. Several (`mode: "auto"`) → they are **ordered**:
   * rooms whose networks match the ones sent in `wifi`, best match first;
   * then rooms nothing is known about (they stay possible);
   * last, rooms whose networks do not match at all;
   * inside each group - and everywhere when no `wifi` was sent - by how alike
     the picture is to the room's pictures (one feature extraction, no
     matching).
4. The sharpest frame is localised in the first room; **the first room with a
   good localisation wins**. If it fails there, the next room is tried, up to
   `max_rooms` (default 3). The rest of a clip is then localised in the room
   that was found. With no success anywhere the answer is the usual failed
   localisation, reported for the most likely room.

```json
"room_choice": {
  "mode": "auto", "hint": "wifi", "networks_sent": 5,
  "chosen": "hall", "rooms_tried": 1, "elapsed_ms": 812.4,
  "candidates": [
    {"map_id": "hall", "label": "Main hall", "wifi_score": 0.71, "wifi_matched": 4, "visual_score": 0.31,
     "tried": true, "success": true, "quality": "good", "num_inliers": 640},
    {"map_id": "side", "label": "Side room", "wifi_score": 0.18, "wifi_matched": 2, "visual_score": 0.44,
     "tried": false, "success": null, "quality": null, "num_inliers": null}
  ]
}
```

* `mode`: `given` (the request named the room - nothing was searched, `wifi`
  is ignored) | `session` | `only_room` | `auto`.
* `hint`: `wifi` (networks were used) | `none` | `invalid` (the `wifi` field
  could not be read: it is **ignored, never an error** - `hint_error` says
  why; a hint must not cost the visitor the localisation).
* `wifi_score`: 0..1, `null` when the room has no list or none was sent.
  `visual_score`: comparable between rooms only roughly (good for an order).
* **Take the room from the answer** (`map_id` at the top level, `chosen`
  here) and name it in the following requests, or keep sending the same
  `session_id` - both keep the search from running again.
* Cost: every room that is tried costs one localisation of one frame (about
  0.5 s on the reference PC), so a wrong first guess makes the first answer
  slower, not wrong.

A list of likely rooms without a picture - for a screen that says "you seem to
be in ...", and for choosing the `location_id` when the room is recognised by
an external service (section 11):

```
POST /maps/candidates     {"wifi": [{"bssid": "..", "rssi": -52}], "only_with_door": true}
-> {"hint": "wifi", "networks_sent": 5,
    "candidates": [{"map_id": "hall", "label": "Main hall", "wifi_score": 0.71, "wifi_matched": 4,
                    "visual_score": null, "portal_confirmed": true}, ...]}
```

### Limits the app has to know

* **Android: reading the list of visible networks needs the location
  permission.** `WifiManager.getScanResults()` requires
  `ACCESS_FINE_LOCATION` (plus `ACCESS_WIFI_STATE`) **and location switched
  on** in the system settings; without them the list is empty. This holds on
  Android 13+ too (the newer `NEARBY_WIFI_DEVICES` permission does not cover
  the scan list). The address of the *connected* network is hidden the same
  way (`02:00:00:00:00:00`). So the visitor is asked for "location" although
  the app does not locate anybody - the app has to say why, and **must work
  when the answer is no** (send no `wifi`; the server then orders by picture).
  *Written from the Android documentation as remembered, not tested on a
  phone: check against the current documentation before building on it.*
* Android throttles scans (a foreground app: four `startScan()` calls in two
  minutes); reading the last results is not limited. One list per visit is
  enough.
* ViroReact / React Native have no call for this: a small native module or a
  library is needed (check its licence).
* iOS gives apps no list of visible networks at all.
* What the hint cannot do: rooms served by the same access points with about
  the same strength (two halves of one hall) get similar scores - then the
  picture decides, as it does without any hint. Access points get replaced
  and moved; after that the staff sends a new list (`"replace": true`).
* Privacy: access-point addresses can be looked up in public databases and
  reveal where a building is. They are stored on the PC that runs the server
  only and are never handed out; do not put them into device logs
  (section 9) either.

Not built, possible later: learning the list from visitors' successful
localisations instead of asking the staff phone.

---

## 13. Several phones at once

Capability `several_phones` (revision 6, server 0.7.0).

**Owner's decision (2026-11-21):** the server has to work with **about five
phones at the same time** - a few test phones looking at one door. It is not
built for fifty; if that is ever needed, the design is thought over again.

The server has one graphics card and localises one clip at a time. What it
does so that five phones are served well:

* **A line, first come first served.** Requests to `/localize` wait their turn
  in the order they arrived; none can be overtaken again and again.
* **Less work per turn when others wait.** With somebody in line a clip is
  localised with fewer frames: two while the session still looks for the room,
  one once it is aligned (three or more observations) and only refines. With
  nobody waiting it is what the request asked for (`max_frames`, default 3).
  Since server 0.8.0 a clip is also answered at its first good frame, line or
  no line (section 6).
* **The answer says what happened**, and gives advice for the rhythm:

```json
"load": {"ahead": 2, "waited_ms": 1840.5, "frames_asked": 3, "frames_used": 2, "stopped_early": false,
         "next_request_after_s": 2.0}
```

  `ahead`: requests that were before this one (in line or being served);
  `waited_ms`: time in line; `frames_asked`: frames the request asked for (at
  most what the clip has); `frames_used`: frames that were really localised;
  `stopped_early`: `true` when a good frame ended the clip before all picked
  frames were localised (fewer frames because of the line is not "stopped
  early"; a single picture always says `false`); `next_request_after_s`: **when to send the next
  clip** - 1 s while the session is not settled, 5 s once it is (alignment
  `ok` from six or more frames: more clips only refine), doubled when the line
  is long. It is advice: an app that follows it keeps the line short for the
  others; nothing is refused if it does not.
* `GET /health` gains `"localize": {"running": 0|1, "waiting": n, "served": n,
  "recent_wait_ms": median, "recent_wait_ms_longest": ..., "recent_work_ms": ...}`
  (the panel shows it as "Phones in line").

Measured with five simulated visitor phones at once, each in its own AR
session, six clips of 2.5 s each (GTX 1050 Ti; **a game was running on the
same card during all of these runs**, so a free card will be faster):

| | door shown after | answer time, median / longest | failed requests |
|---|---|---|---|
| before (server 0.6.0, plain lock) | 4.2 - 11.2 s | 7.5 s / 18.9 s | 0 |
| now | 3.1 - 4.7 s | 2.8 s / 5.2 s | 0 |
| now, while the server builds another room | 21 - 23 s | 2.1 s / 23.0 s | 0 |

All five phones got the door in every run, 5.4 - 7.2 cm from where the staff
put it.

**What to know for a test with several phones:**

* **Do not scan a room while visitors are localising.** The build runs on the
  same card: every phone's first answer took over 20 s in that run. It still
  worked, but it looks like a hang. Scan first, then let the visitors in.
* A phone that has its door should slow down (`next_request_after_s`). Five
  phones that all keep sending clips as fast as they can get an answer every
  3 s instead of every 1 - 2 s; the door does not get better from that.
* All phones see **the same door record**; each has its own AR session and its
  own alignment, so the door stands at the same place in the room for all of
  them only as well as each phone's alignment is (centimetres, see above).
* Sessions live in the server's memory (30 minutes without a request, and
  they do not survive a restart of the server - the phone then simply
  localises again).
* Not covered: fairness between phones beyond the order of arrival, limits per
  device, more than one graphics card.

**Keeping what the phones send** (for looking at a failure afterwards): start
the server with `--keep-incoming [FOLDER]` (or `LOCSERVER_KEEP_INCOMING`).
Then every `/localize` leaves a folder with the clip, its `session.jsonl`, the
form fields and the answer; recordings are kept with their build log even when
refused or replaced by a newer one; `requests.jsonl` has one line per request
with status, duration and the reason of a refusal; `localizations.csv` has one
row per answered `/localize` (result, quality, matches, inliers, times,
alignment, `door_shift_m`, `door_spread_m`, the folder). `GET /health` says
`"keeps_incoming": true`. Off by default. Nothing changes for the app.

## 14. The room in 3D and the verdict on the scan

Capabilities `room_model` and `scan_quality` (revision 7, server 0.8.0).

### The 3D model

```
GET /maps/{map_id}/model               -> model.bin (application/octet-stream)   404 when the room has none
GET /maps/{map_id}/model?format=ply    -> the same as binary PLY (vertices with colours and normals, faces)
GET /maps/{map_id}/model/info          -> {"map_id", "frame_id", "scale_m_per_unit", "model": {numbers below}}
```

Every map build (and every `POST /maps/{id}/room/rebuild`) makes the room as
one coloured surface: the depth network's picture of every map image that
shows something new, made metric with the map's own 3D points (`1/z = a·d + b`
per image, then a smooth correction across the image fitted to the same
points), fused into a 3 cm voxel grid (TSDF) and turned into triangles. It is
in **the frame of the map** - the frame of `room.json` and of the door - in
map units (`scale_m_per_unit`: metres per unit; `1.0` for every map built from
a phone recording). So the door, the plan and the model can be drawn together
without any conversion; an AR client that has the alignment
(`T_arworld_from_map`) can place the model in its world the same way as the
door.

`model.bin` (little-endian, every block padded with zeros to a multiple of 4 bytes):

| Bytes | Content |
|---|---|
| 4 | `LRM1` |
| 4 + 4 + 4 + 24 | number of vertices N (uint32), number of triangles M (uint32), voxel size (float32), bbox min xyz and max xyz (float32) |
| 12 N | positions, float32 x, y, z |
| 3 N (+pad) | colours, uint8 R, G, B |
| 3 N (+pad) | normals, int8 × 127, pointing into the room (towards where the camera was) |
| 12 M | triangles, uint32 vertex indices, counter-clockwise seen from inside the room |

`model.json` / `model/info`: `vertices`, `triangles`, `area_m2` (surface),
`voxel_m`, `grid`, `bbox_min`, `bbox_max`, `images_used`, `images_tried`,
`images_rejected`, `depth_median_rel_error` (how far the depth network was
from the map points before the correction) and
`depth_median_rel_error_corrected` (after it), `floating_triangles_removed`,
`fused_on` (`cuda` or `cpu`), `build_time_s`, `bytes`, `created_utc`.

First real room (2026-11-21, 153 map images, 97 of them new): depth error
3.2 % before, 1.8 % after the correction; 53,169 vertices, 99,720 triangles,
35 m² of surface, 2.2 MB; 2 min of depth + 6 s of fusion on a GTX 1050 Ti.

**What it cannot show**: only what the phone saw. Behind furniture, above the
highest look and in directions never looked at there are holes; a scan made
from one spot shows the room as seen from that spot. The verdict below says
when that is the case.

Rows of `GET /maps` and of `/monitor/state` carry `"model": {"available": true,
"vertices", "triangles", "area_m2", "bytes", "created_utc"}` (or
`{"available": false}`). A re-scan replaces the model with the room.

The room plan (section 4) is made from the same depth since server 0.8.0
(`sources` contains `mono_depth_corrected`; before: 40 frames spread in time),
and walls that are within 12 degrees of the room's two main directions are
turned onto them when most of the wall surface agrees (`stats.squared`):
on the first real room the walls stood 1-11 degrees off and the corners at
83-97 degrees, while the fused surface put 71 % of the vertical area within 10
degrees of two square directions.

### The verdict on the scan

`GET /maps/{id}` has `scan_quality`; rows of `GET /maps` and `/monitor/state`
have it in short as `"scan": {"verdict", "summary", "issues": [codes]}` (`null`
for maps built before server 0.8.0 that were not rebuilt). The job `result`
of a build carries the whole object.

```json
{
  "version": 1,
  "verdict": "rescan",
  "summary": "Scan the room again: The scan was made from one spot: ...",
  "issues": [
    {"code": "one_spot", "value": 1.1, "limit": 1.5,
     "text": "The scan was made from one spot: the phone stayed within 1.1 x 0.8 m. The room is known only as seen from there.",
     "do": "Walk through the room while recording: along the walls, and through the places where visitors will stand."}
  ],
  "poses_from": "recording",
  "motion": {"duration_s": 100.4, "poses": 824, "footprint_m": [1.1, 0.84], "footprint_area_m2": 0.71,
             "floor_cells_visited": 9, "path_m": 9.0, "turned_deg": 1109, "directions_seen_share": 1.0,
             "pitch_deg": {"lowest": -68.4, "median": -14.8, "highest": -11.5},
             "distinct_views": 53, "repeated_share": 0.45, "standing_still_share": 0.17},
  "walls": {"walls": 5, "corners": 3, "walls_seen_share": 0.48, "least_seen_wall_share": 0.21},
  "frames": {"selected": 165, "in_map": 153, "share": 0.93},
  "limits": {"footprint_min_m": 1.5, "look_down_deg": -30.0, "look_up_deg": 15.0, "repeated_share_max": 0.35,
             "walls_seen_min": 0.45, "registered_min": 0.7, "directions_min": 0.75}
}
```

| Field | Meaning |
|---|---|
| `verdict` | `good`; `limited` = works, but only where and how it was scanned (one or two issues); `rescan` = three issues or more, or less than half of the frames made it into the map |
| `summary` | one English sentence for the staff, the issues' `text` joined |
| `issues[].code` | `one_spot`, `never_looked_down`, `never_looked_up`, `repeated_views`, `not_all_around`, `walls_poorly_seen`, `frames_lost` |
| `issues[].value` / `limit` | what was measured and the limit it missed (units of the matching `limits` key) |
| `issues[].text` / `do` | what is wrong and what to do differently, English, for the staff screen |
| `poses_from` | `recording` (the phone's poses of the whole recording) or `map_images` (only the cameras of the map: a room rebuilt without its recording) |
| `motion.footprint_m` | the patch of floor the phone moved over, long and short side (2nd to 98th percentile), metres |
| `motion.pitch_deg` | how far the phone looked down (`lowest`) and up (`highest`), degrees above the horizon |
| `motion.repeated_share` | share of the recording that shows a view it already had (same 0.5 m floor cell, 20° of heading, 20° of tilt, after the first 1.5 s); `standing_still_share`: moved < 3 cm and turned < 3° within a second |
| `motion.directions_seen_share` | share of the 18 compass sectors of 20° that were looked at |
| `walls.walls_seen_share` | share of the plan's wall area that was seen (furniture in front counts as not seen) |
| `frames` | frames chosen from the recording, and how many of them are in the map |

The thresholds are choices set from the first real scan (100 s from a patch
of 1 x 1 m, three turns on the spot, the last 35 s standing still - the map
recognised the room from there, but a visitor looking down at a table 2 m away
was not recognised) and are sent along in `limits`. The app shows `summary`,
or `verdict` with the list of `text` + `do`; it decides nothing from it - the
room works as long as the build succeeded.

**What processing cannot cure** (and so only a new scan can): views the phone
never had - other places in the room, the phone tilted down the way visitors
hold it, walls above the highest look, walls behind furniture. When a
recording has more frames than the map takes (200), frames that repeat a pose
(standing still, coming back) are left out first, so that they do not crowd
out new views (`frame_selection.dropped_same_pose` in `map.json`); the server
squares walls and bends the depth onto the map points - but it cannot invent
a view.

---

## Change log

* 2026-11-20 — first draft.
* 2026-11-20 — implemented. Added (no changes to drafted fields):
  `openings[].height_measured`, `key_frames`, `stats`, source `sfm_points`;
  recording advice changed from "turns/walks" to "walks" (parallax is needed).
* 2026-11-20 — section 9 (devices, device log) drafted; capability `device_log`.
* 2026-11-20 — section 9 implemented as drafted (server 0.3.0); new capabilities
  `device_log` and `monitor_ui` (the latter: the server has the panel at `/ui`).
* 2026-11-21 — first phone captures ([app/docs/capture-format.md](https://github.com/BRANDAY/markerless-ar-vr-portal/blob/main/app/docs/capture-format.md)): section 2 says
  how the files are read; a recording that is too short or does not move is
  refused at upload with `X-Error-Code`; the minimum of 10 pose lines became
  30 lines and 3 s; mesh layout of the app confirmed.
* 2026-11-21 — **revision 3, server 0.4.0: two modes of the app** (owner's
  decision: a staff member places the door, visitors receive it).
  Section 5 rewritten: the staff's door carries `width` / `height`, the Door
  object gains `confirmed`, `suggested`, `updated_utc`, `placed_by`;
  `PUT /maps/{id}/anchors/portal` accepts `width`, `height` and works without
  `/localize` in the recording's own AR session (new upload field
  `session_id`); its answer gains `alignment_used` and `portal`. Accepting the
  suggested doorway stays `PUT /maps/{id}/portal` (source `selected`) and now
  replaces a door placed by hand; `DELETE /maps/{id}/portal` removes the door
  of either kind.
  `GET /maps` gains `portal_confirmed`, `portal_size`, `vps`. New: header
  `X-Device-Role`, `PATCH /maps/{id}` and `DELETE /maps/{id}` (section 10),
  the `vps` entry of a room (section 11). Capabilities `staff_door`,
  `door_size`, `rooms_admin`. Changed meaning to mind: `width` / `height` of a
  `manual` door are no longer always `null`, and a rebuilt room loses its door.
  Planned and described, not built: staff PIN on the server (section 10).
* 2026-11-21 — **revision 4, server 0.5.0: one door for every way of
  recognising the room** (owner: the approach to the door has to fit Advanced
  VPS so that switching is seamless). Section 11 rewritten: `vps.door` (a
  second copy of the door in the service's frame, revision 3) is **removed and
  refused with 422**; the room stores `location_id` and the **bridge**
  `T_map_from_service` with an error estimate and the time it was measured
  (`PATCH ... vps.bridge`, new `POST /maps/{id}/vps/bridge`). New fields:
  `frame_id` (Door object, `GET /maps`, `/localize`), `recognition` in
  `GET /maps`. A new scan drops the bridge together with the door. Section 5
  and 6 say that the app places the door from `alignment.T_arworld_from_map`
  and the door record; `alignment.portal` stays for compatibility. Capability
  `service_bridge`.
* 2026-11-21 — **revision 5, server 0.6.0: Wi-Fi as a hint for the room**
  (owner: Wi-Fi tells only in which room, the door is found from the picture).
  New section 12. `/localize`: `map_id` may be left out - the server orders
  the rooms (Wi-Fi networks sent in the new field `wifi`, then visual
  similarity) and tries them, new fields `max_rooms`, `only_with_door`, the
  answer gains `room_choice`. New: field `wifi` of the recording upload,
  `PUT` / `DELETE /maps/{id}/wifi`, `POST /maps/candidates`; `GET /maps`
  gains `wifi` (counts only - addresses are never returned). **Changed
  behaviour:** `/localize` without `map_id` on a server with several rooms
  used to answer `422`; it now looks for the room. Capability `wifi_hint`.
* 2026-11-21 — server 0.7.1, revision unchanged: `progress` and `eta_s` of a
  build job follow the amount of work and the pace of the build (before:
  fixed shares per stage); a build of a long scan takes about 20 minutes and
  has no time limit on the server - the app must keep polling.
* 2026-11-21 — server 0.7.1, revision unchanged: the answer of `/localize`
  gains `door_stability` (how far the door moved between the requests of one
  AR session; section 6). With `--keep-incoming` every answered request is
  also a row of `localizations.csv`. Numbers for a report; the app need not
  read them.
* 2026-11-21 — **revision 6, server 0.7.0: several phones at once** (owner:
  about five phones looking at one door, not fifty). New section 13.
  `/localize` requests are served in the order of arrival; under load a clip
  is localised with fewer frames; the answer gains `load` (with
  `next_request_after_s`, advice for the app's rhythm); `GET /health` gains
  `localize` and `keeps_incoming`. Server option `--keep-incoming` keeps
  everything the phones send. Capability `several_phones`. Nothing was removed
  or changed in meaning.
* 2026-11-21 — room plan with `status: "partial"`: `reason` now names what was
  missing and what to do when wall-like surfaces were seen over too little of
  their height (text for the user, e.g. "fewer than two walls were found: 2 more
  wall-like surfaces were seen over less than 1.2 m of height ... tilt the phone
  up and down so that the walls are seen from the floor to the ceiling"); the
  same text is among the job's `warnings` as "room plan is partial: ...".
  No field changed; show `reason` as it is.
* 2026-11-21 — **server 0.8.0: lessons of the first run
  on a phone.** `/localize` answers a clip at its first good frame (`frames[]`
  and `load.frames_used` say what was localised, new `load.stopped_early`,
  new form field `all_frames` switches it off). **Changed behaviour:** only
  `good` frames become observations of the alignment; a request with weak
  frames only leaves an earlier alignment as it is, and without one answers
  `alignment.status: "failed"` with the new `reason_code: "weak_only"`,
  `T_arworld_from_map: null` and no `portal` (section 6).
  `alignment.from_weak_localization_only` is removed. Server: a second server
  on the same maps or work folder refuses to start (exit code 4).
* 2026-11-21 — **revision 7, server 0.8.0: the room in 3D and the verdict on
  the scan** (owner: "чтобы оно построилось в полноценную комнату и в 3D ее
  подняло, чтобы можно было смотреть, где дверь"). New section 14:
  `GET /maps/{id}/model` (`model.bin`, or `?format=ply`), `GET
  /maps/{id}/model/info`, `scan_quality` in `GET /maps/{id}` and in the job
  result, `model` and `scan` in the rows of `GET /maps`. A build has 8 stages
  (new `model`, before `finalize`); a `room_plan` job has 4. The room plan is
  made from the corrected depth of every new map image and its walls are
  squared to the room. Over the limit of 200 frames, frames that repeat a
  pose are left out first when the map is built. The panel shows the model and lets the staff move the door (it saves
  with the same `PUT /maps/{id}/anchors/portal`). Capabilities `room_model`,
  `scan_quality`. Nothing was removed; `stage_count` changed from 7 to 8.
