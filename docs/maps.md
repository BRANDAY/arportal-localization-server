# Maps and room plans

How a map of a room is built from a recording, and how the room plan (floor, walls, doorways) and the 3D model are made from it. Back to the [README](../README.md).

## Build a map

A map is built once from a walk through the room.

```powershell
# your own room: put the video at data\input\room.mp4
uv run locserver-build-map data\input\room.mp4 --map-id room

# the public test sequence (fetch it with .\scripts\get_test_data.ps1)
uv run locserver-build-map data\datasets\tum_fr1_room\rgbd_dataset_freiburg1_room --map-id tum_room --every 8
```

Accepted inputs:

| Input | Scale of the map |
|---|---|
| video file (`.mp4`, `.mov`, …); the phone's rotation tag is honoured | arbitrary ("map units") |
| folder of images | arbitrary |
| ViroReact AR recording folder (`video.mp4` + `session.jsonl`) | **metric**, map frame = AR world of the mapping session (y up) |
| TUM RGB-D sequence folder (`rgb.txt` + `groundtruth.txt`) — test data | **metric** (motion-capture frame) |

What happens: frames are subsampled (`--fps 3` by default, at most
`--max-frames 200`), from every window only the sharpest frame is kept, frames
far below the median sharpness are rejected, images are scaled to
`--max-size 1024`; ALIKED features are extracted; each frame is matched with its
6 successors and its 8 most similar other frames (loop closure); COLMAP
verifies the matches and runs incremental SfM with a single shared camera whose
focal length and radial distortion are self-calibrated. In a sequential capture,
short runs of images that "jump" off the camera path (a step more than 8× the
median step away and back) are treated as wrongly registered and left out of
the map (`dropped_outlier_images` in `map.json`).

If the capture carries metric camera poses (AR recording, test data), they are
used twice: as position priors inside COLMAP's bundle adjustment (σ = 5 cm,
robust loss), which stops the model from drifting, and for a final RANSAC
similarity fit that makes the map metric. `map.json` reports how well the model
agrees with those poses (`metric_alignment`: inliers within 10 cm, RMS, max).
`--no-pose-priors` keeps only the final fit, `--no-poses` ignores the poses.

A plain video cannot tell how large the room is, so its map is **not metric**
(`"metric": false` in `GET /maps`). The scale is then obtained from the phone's
AR tracking at run time — see [alignment](api.md#alignment-to-the-ar-session).

Tips for the mapping video (they matter more than any parameter):

* walk slowly (≈ 0.3 m/s) and move sideways — pure rotation on the spot gives
  no depth; 40–90 s is plenty for one room;
* cover the area around the future doorway from the positions and heights from
  which users will look at it; close the loop (end where you started);
* landscape or portrait both work, but use the orientation the app will use;
* lights on, no people walking through, avoid pointing at blank walls only.

The output is printed as JSON (registered images, 3D points, reprojection
error, timings) and stored in `data\maps\<map-id>\`:

```
map.json        metadata: metric flag, scale, camera, statistics, build options and timings
anchors.json    named poses in map coordinates (edited through the API)
room.json       the room plan (maps built from a recording; see "Room plan and automatic doorway")
model.bin       the room as one coloured 3D surface, map coordinates (+ model.json with its numbers; server 0.8.0)
features.npz    everything the server needs: keypoints, descriptors, 3D points, poses, VLAD index
sfm\            the COLMAP model (open it with the COLMAP GUI if you like)
points.ply      the sparse point cloud (MeshLab, CloudCompare)
images\         the mapping frames
```

Rebuilding a map (`--overwrite`) creates a new coordinate frame; existing
anchors are therefore moved aside to `anchors.stale.json` instead of being kept.

Maps that are only tests (the test sequence, simulator runs) belong in
`data\maps-trial\` (not read by the server, not in git): the app lists every
map of `data\maps\` as a room. Moved there on 2026-11-21: `app_e2e`,
`sim_room`, `tum_room`, `tum_room_sfm_only` - move one back to use it again.

## Room plan and automatic doorway (API v2)

The app can upload a recording of the room; the server builds the map in the
background and works out a simple plan of the room from it: floor, ceiling,
walls (rectangles), corners and **door openings**. The portal is then placed
into the best opening automatically - nobody has to position it by hand. If no
doorway is found the answer says so (`source: "none"`); a position is never
made up. The full contract for the client is in
[`docs/api-v2.md`](api-v2.md); this section is the server-side view.

```powershell
# what the app does (reference client): upload, follow the progress, print the plan
uv run python scripts\demo_room_upload.py <folder with video.mp4 + session.jsonl> --map-id room

# recompute the plan of an existing map by hand, with a top-down picture
uv run python scripts\room_plan.py room --plot plan.png

# fetch the two extra models before the first use (otherwise downloaded on first use: 752 MB)
uv run python scripts\get_models.py
```

**How it works** (`src/locserver/roomplan.py`, `roomstage.py`):

1. *Dense depth.* Every map image that shows something new (an image within
   4 cm and 3 degrees of an earlier one is skipped) goes through Depth Anything
   V2 Small, which gives depth only up to an unknown scale and shift per image.
   Both are fitted to the map's own 3D points visible in that image, then a
   smooth correction across the image bends the depth onto the same points, so
   the depth becomes metric and consistent with the map (first real room:
   median error at the map points 3.2 % before, 1.8 % after the correction).
   Images whose depth does not reproduce those points well (fewer than 70 %
   within 8 %, or a median error above 4 %) are left out of the plan. The same
   depth makes the 3D model (below). Before server 0.8.0: 40 key frames spread
   in time, without the correction.
2. *Floor, ceiling, walls.* The recording's ARCore poses make the map metric
   and gravity-aligned, so the floor is simply the lowest strong horizontal
   level and walls are vertical planes. Walls are found by RANSAC on the points
   with a horizontal normal; a plane only seen *through* another wall (the
   corridor behind an open door) and a plane with a parallel one close behind
   it (a cupboard) are discarded. Walls within 12 degrees of the room's two
   main directions (found from the normals of all wall points) are turned onto
   them when most of the wall surface agrees - a slanted wall stays slanted.
   Corners are intersections of neighbouring walls.
3. *Open doorways - geometry.* Every depth ray that crosses a wall plane says
   either "the surface is here" or "I measured something well behind it". A
   floor-standing, door-sized block of the second kind is an opening; a window
   does not reach the floor and is ignored.
4. *Closed doors - image detector.* Grounding DINO looks for "door / doorway"
   in the key frames. Each box is projected onto the wall it looks at
   (perspective-correct), must stand on the floor and have a door's size, and
   must not float in front of the wall (an open door leaf does). Boxes are
   merged across frames; one frame alone never suffices.
5. *Confidence.* Both kinds of evidence are combined; the best opening is used
   automatically from confidence 0.5.

A room mesh from the phone (OBJ/PLY, optional upload) adds points to step 2.

**The room in 3D** (server 0.8.0, `src/locserver/roommodel.py`): after the plan
the same depth images are fused into a 3 cm voxel grid (TSDF, on the GPU) and
turned into one coloured surface, `model.bin` next to the map, in the map's
frame (the frame of the plan and the door). `GET /maps/{id}/model` serves it
(`?format=ply` for MeshLab / Blender), `GET /maps/{id}/model/info` its numbers.
The panel draws it in its 3D view together with the walls and the door, and
there the door can be selected, moved on the floor, turned and resized and
saved (the same `PUT /maps/{id}/anchors/portal` the staff phone uses). Without
a browser: `uv run python scripts\render_room_model.py data\maps\<room> --out
model.png` (view from above + four views). It shows only what the phone saw:
holes behind furniture and where it never looked.

**The verdict on the scan** (`src/locserver/scanquality.py`): every build judges
the recording from the phone's own poses - how large the patch of floor was,
how far the phone looked down and up, how much of the recording only repeats
earlier views, how much of the walls was seen, how many frames made it into
the map - and says `good`, `limited` or `rescan` with each reason and what to
do differently (`scan_quality` in `GET /maps/{id}`, shown in the panel; the
fields are in [`docs/api-v2.md`](api-v2.md#14-the-room-in-3d-and-the-verdict-on-the-scan)).
The first real scan (100 s turning on a patch of 1.1 x 0.8 m, never tilted
above -11 degrees, 45 % repeats) is a `rescan`: it works from where it was
made, but no processing can add the views it never had.

The build runs in a separate process (`locserver.jobworker`), one at a time;
`/health`, the job polling and `/localize` stay responsive. The localisation
models and the room-plan models are never on the GPU in the same process.

### Measured (room plan)

*Synthetic rooms* (`tests/test_roomplan.py`, exact ground truth, depth rendered
by ray casting; with 1 % depth noise, a rotated room, a cupboard and a window):
the tests require corners within 6-12 cm, the floor within 3 cm, the doorway's
position within 8-12 cm and its width and height within 12 cm (these are the
asserted limits, not a statistic); a closed door is found only with detector
boxes; a room with a closed door and no detector reports no opening.

*Public sequence* (TUM `freiburg1_room`: a cluttered office filmed with a
hand-held Kinect - no door ground truth, walls mostly hidden behind desks and
shelves, so this is a hard case and only the walls can be checked). Reference:
the same code fed with the Kinect's measured depth instead of the depth network.

| | Result |
|---|---|
| Network depth vs. Kinect depth, per key frame | median error 3.5 %; 7 of 40 frames (one stretch of the walk where the map itself is weak) were 25-34 % off |
| ...after leaving out frames by the rule of step 1 (17 of 40 dropped) | every remaining frame within 1-6 % |
| Main wall (4.9 m), network depth vs. Kinect depth | 5.9 cm, 0.7 deg (20.6 cm, 4.0 deg before that rule) |
| Other walls | found with Kinect depth (4 walls), **not** with network depth: only 2 of them were seen in the frames that passed |
| Floor level (true value 0 in this dataset) | 7 cm (network depth), 5 cm (Kinect depth) |
| Door detector on the 40 key frames | at score 0.30 it also fires on monitors, windows with blinds and posters (0.33-0.40); wooden-framed glass panels reach 0.48-0.53; the one real open doorway in view scores 0.58 - hence the 0.42 threshold and the three-frames rule |
| Time for the room plan (GTX 1050 Ti, 40 key frames) | 65-190 s |
| End to end through the running server: a recording in the phone's file shape cut from the same sequence (10 s, 188 frames, 32 used), sent by `scripts\simulate_phone.py` | upload, 7 stages (8 from server 0.8.0) with percentages, map + plan after 225-246 s; numbers in [Without a phone](guide.md#without-a-phone-the-simulator) |
| Repeatability: that recording built three times (SfM is not deterministic) | the map is the same every time (31 of 32 cameras within 10 cm of the recording; floor level -0.07 / -0.04 / -0.05 m). The plan is not: 2 walls + 1 corner + a door candidate (0.51) once, no wall twice - the two walls are seen over 0.8-1.1 m of height, at the 1.2 m limit. On a short desk-level clip the plan is a coin toss; the job result and the panel now say why |
| (correction, 2026-11-21) | two rows that stood here before were measured with a test recording whose vertical axis was wrong (z-up poses declared as y-up - an error in the test data, not in the server) and were removed |
| Server responsiveness during a build | 514 polls of `/health` + `/jobs/{id}` during one build: worst 139 ms and 22 ms. In the very first build a single poll took 17 s; it was not reproduced and its cause was not found |

**What this says about a real room: nothing yet.** No full recording from a
phone exists so far (two accidental captures of one second settled the file
format, nothing more). Expect the result to depend mostly on how the room was filmed
(see below) and on how much bare wall is visible.

### Recording advice (what makes or breaks the plan)

* **Walk, do not only turn.** Turning on the spot gives no parallax; the map's
  3D points become unreliable, the depth fitted to them is wrong by tens of
  per cent and the walls move with it. An arc or loop of a few metres is enough.
* Show the floor-wall edges and the whole door (both jambs, the top, the floor
  in front of it) from at least two positions 1.5 m or more away.
* Tilt the phone up and down along every wall: a wall counts only when it is
  seen over at least 1.2 m of its height (lower things are taken for furniture).
* Record the door in the state it will have later: an open doorway is found by
  geometry, a closed door only by the detector.
