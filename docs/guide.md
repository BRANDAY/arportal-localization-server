# User guide: install, run, connect a phone

How to install the server on a Windows PC, start it, watch it in the monitoring panel and connect a phone - or try everything without a phone. Back to the [README](../README.md).

## Quick start for a new machine

For a Windows PC that has never seen this project (a colleague's laptop):

```powershell
# 1. tools: git and uv (https://docs.astral.sh/uv/) - nothing else
git clone <repository url> ; cd localization-server

# 2. environment (Python 3.13 and all packages; ~3 GB download, ~10 GB disk)
uv sync
uv run pytest                               # 220 tests, no GPU needed, about 5 minutes (4 of them need the phone captures and are skipped without them)

# 3. a map: either your own room video ...
uv run locserver-build-map data\input\room.mp4 --map-id room
#    ... or the public test sequence (782 MB download)
.\scripts\get_test_data.ps1
uv run locserver-build-map data\datasets\tum_fr1_room\rgbd_dataset_freiburg1_room --map-id tum_room --every 8

# 4. start the server: double click "Start AR Portal Server.cmd" in this folder (it opens the panel and
#    shows the address to type into the app), or from this window:
uv run locserver-serve --panel

# 5. no phone at hand? two simulated ones walk through the whole scenario: a staff
#    phone scans the room and places the door, a visitor phone gets room and door
#    (second PowerShell window; needs the test sequence of step 3; about 6 minutes)
uv run python scripts\simulate_phone.py

# 6. phone cannot connect? this read-only check says why and prints the fix
uv run locserver-doctor
```

**The two modes of the app (server 0.4.0).** A *staff member* scans a room
once, places the door and saves it on the server; a *visitor's* phone has
nothing but the app - it gets the room and the door from the server and only
has to look around. What the server offers for that: section 5, 7, 10 of
[`docs/api-v2.md`](api-v2.md); what the simulator shows of it:
[Without a phone](#without-a-phone-the-simulator).

**One door, several ways to find the room (server 0.5.0).** The door is one
record in the room's frame. Whatever recognises the room - this server, or an
external service such as ReactVision Advanced VPS - only says where the room
is in the phone's AR world; the app puts the same door there. For a second
way the room stores its place at that service and a *bridge* (how the
service's map lies in the room's frame, with an error estimate), measured
once by the staff phone: section 5 and 11 of the API document.

**Which room? (server 0.6.0)** A visitor's phone does not have to say in which
room it is: `/localize` without a room id tries the rooms itself. The Wi-Fi
networks the phone sees only put the rooms in an order (the staff phone
leaves the networks seen in a room with it); where the phone stands is found
from the picture alone, and without any Wi-Fi the rooms are tried by how alike
the pictures are. Section 12 of the API document.

**Several phones at once (server 0.7.0).** The server is meant for about five
phones looking at one door at the same time (not fifty): `/localize` requests
are served in the order they arrive, a clip costs less work while others
wait, and each answer says how long it stood in line and when to send the
next clip. Do not scan a room while visitors are localising - the build uses
the same graphics card. Section 13 of the API document.

**Looking at a failure afterwards.** `uv run locserver-serve --panel
--keep-incoming E:\VR-FESB\incoming` keeps everything the phones send: every
clip with its answer, every recording with its build log (also a refused
one), and one line per request in `requests.jsonl`. Recordings of a real room
are private - keep that folder outside the repository.

**Numbers for a report.** Every answered `/localize` is one row of
`localizations.csv` in that folder (it opens in a spreadsheet) and one row of
the panel's "Localisations" list: found or not, quality, matches, inliers,
time taken and time in line, the alignment with its residual, and **how far
the door moved since the previous request of the same AR session**
(`door_shift_m`) together with the session's usual distance from its middle
position (`door_spread_m`). The same numbers are in the answer itself as
`door_stability`. A door that jumps less with every request and settles within
a few centimetres is what a working localisation looks like.

**State of verification (2026-11-21).** Everything runs end to end with the
simulated phones and with public test data. From a real phone the server has so
far only read two accidental one-second captures (enough to settle the file
format, see [Room plan](maps.md#room-plan-and-automatic-doorway-api-v2)); **a full
recording of a real room has not been processed yet**, so map quality, room plan
and doorway detection in a real room are unknown.

Nothing is tied to a particular PC, user, drive or Wi-Fi network: all paths
default to folders inside the project, and the address is whatever the PC has
on the network it is currently connected to. Then continue with
[Connect a phone](#connect-a-phone).

## Setup (Windows)

Requirements: Windows 10/11, [uv](https://docs.astral.sh/uv/), git, about
10 GB of disk (4.5 GB environment + 4.9 GB uv cache, which `uv cache clean`
frees again). Python 3.13 is installed by uv if missing. No conda,
COLMAP binary, ffmpeg, Docker or compiler is needed.

```powershell
cd localization-server
uv sync            # creates .venv and installs everything (~3 GB download)
uv run pytest      # 220 tests, no GPU needed, about 5 minutes
```

By default everything stays inside the project folder or in the normal
per-user caches:

| What | Default location | Override |
|---|---|---|
| virtual environment | `.venv\` in the project | `UV_PROJECT_ENVIRONMENT` |
| uv package cache | uv's per-user cache | `UV_CACHE_DIR` |
| model weights (48 MB, downloaded on first use) | `%USERPROFILE%\.cache\torch` | `TORCH_HOME` |
| maps | `data\maps\` | `LOCSERVER_MAPS_DIR` or `--maps-dir` |
| per-device calibrations | `data\calibration\` | `LOCSERVER_CALIB_DIR` |
| public test data | `data\datasets\` | `LOCSERVER_DATASETS` |
| evaluation reports, upload scratch space | `data\work\` | `LOCSERVER_WORK` |
| listen address / port / server name | `0.0.0.0` / `8077` / host name | `LOCSERVER_HOST`, `LOCSERVER_PORT`, `LOCSERVER_NAME` or `--host`, `--port`, `--name` |

**Optional: large files on another drive.** If the system drive is small,
dot-source `env.ps1` in each new PowerShell window *before* `uv sync` / `uv run`:

```powershell
. .\env.ps1 -Root D:\locserver-data     # venv, caches, weights, test data and reports go there
```

To make that permanent for one machine, create an untracked `env.local.ps1`
next to it containing `$env:LOCSERVER_ROOT = "D:\locserver-data"`; then plain
`. .\env.ps1` is enough. Without a root, `env.ps1` changes nothing. (In the
examples below, test-data paths are written for the default layout.)

An ordinary PowerShell window of Windows **refuses** `. .\env.ps1` ("running
scripts is disabled on this system" - the default script policy). Open the
window with `powershell -ExecutionPolicy Bypass` (valid for that window only),
or simply start the server with a double click on `Start AR Portal
Server.cmd`, which takes care of it ("Run the server" below).

**GPU.** The project pins the CUDA 12.6 build of PyTorch 2.14.1 because it is
the last one that still supports GTX 10xx cards (see "GPU support"). It also
runs on newer NVIDIA cards up to the RTX 40 series. On a machine without an
NVIDIA GPU, or with one that this build does not support (e.g. RTX 50 series),
the server falls back to the CPU automatically: everything works, a query then
takes about 5 s instead of under 1 s. To use such a GPU, change the index in
`pyproject.toml` (`[[tool.uv.index]]` and `torch==...`) to a newer CUDA build.

### Open in VS Code

1. *File → Open Folder…* → the `localization-server` folder. In a clone of the app repository,
   `vr-fesb.code-workspace` in its root opens the server and the app in one window.
2. Install the *Python* extension (`ms-python.python`).
3. Run `uv sync` once (above), then *Ctrl+Shift+P → Python: Select Interpreter* and choose
   `.venv\Scripts\python.exe`. With `env.ps1 -Root <folder>` the environment is in
   `<folder>\venv\Scripts\python.exe` instead.
4. Tests: in the *Testing* panel choose *pytest* and the folder `tests`, or run `uv run pytest`
   in the terminal.
5. Start the server with a double click on `Start AR Portal Server.cmd`, or in the terminal of
   VS Code as in "Run the server" below.

Android Studio is not needed for the server.

## Run the server

### The simple way: a double click

Double click **`Start AR Portal Server.cmd`** in this folder (Windows
Explorer). That is all:

1. a window "AR Portal Server" opens and says **STARTING ...**;
2. the panel opens next to it and shows "Server is starting…" - it turns into
   the live panel by itself as soon as the server answers (about half a
   minute: the recognition models are loaded);
3. the window then shows

   ```
   ============================================================================

      SERVER IS RUNNING      ("MY-PC", version 0.8.0)

      ADDRESS FOR THE PHONE:
          http://192.168.1.50:8077
        The app finds it by itself ("Find automatically"); type it in if it does not.
        Test from the phone's browser: http://192.168.1.50:8077/health   (no answer? run: uv run locserver-doctor)

      Panel on this PC:  http://127.0.0.1:8077/ui

      TO STOP THE SERVER: close this window (or press Ctrl+C).

   ============================================================================
   ```

**To stop the server, close that window.** The panel then says "Server is not
running" and comes back by itself when the server is started again.

* A second double click while the server runs starts nothing: the window says
  **THE SERVER IS ALREADY RUNNING**, shows the address for the phone and opens
  the panel.
* If something is missing, the window says what and what to do (the Python
  environment is not installed yet -> `uv sync`; the port is used by another
  program -> which one), and it stays open until a key is pressed. It never
  closes silently.
* A shortcut on the desktop: double click `Create Desktop Shortcut.cmd` once.
  It is not created automatically.
* Everything shown in the window is also written to `<work>\server.log`
  (`data\work`, or `LOCSERVER_WORK`), and everything the phones send is kept
  under `<work>\incoming` (another folder: `$env:LOCSERVER_KEEP_INCOMING =
  "D:\somewhere"` in `env.local.ps1`; `"off"` switches it off) - see "Looking
  at a failure afterwards" above.
* Another port: `"Start AR Portal Server.cmd" -Port 9000` from a command
  prompt; without the panel window: `-NoPanel`.
* **One server per data folder.** A second server on another port with the
  same maps or work folder refuses to start (`COULD NOT START: another
  localization server already works with the data folder ...`, exit code 4,
  with the process id, port and start time of the first). At its start a
  server tidies up unfinished builds, which would be the running builds of the
  first one. A server that crashed does not block the next start. For a second
  server give it its own folders (`LOCSERVER_MAPS_DIR`, `LOCSERVER_WORK`).

The start file needs nothing changed on the PC: it calls PowerShell with
`-ExecutionPolicy Bypass` for its own script only, loads `env.ps1` (and with it
the untracked `env.local.ps1`), and runs the server with the Python of the
environment that `uv sync` made.

### By hand, from a terminal

```powershell
uv run locserver-serve                 # all network interfaces, port 8077, all maps in data\maps
uv run locserver-serve --panel         # the same, and open the monitoring panel in its own window
uv run locserver-serve --port 9000 --name "Lab laptop" --device cpu --maps-dir D:\maps
```

**If the large files are on another drive** (`env.local.ps1` sets
`LOCSERVER_ROOT`), the environment has to be loaded into the window first -
and in an ordinary PowerShell window of Windows that line is **refused** ("…
cannot be loaded because running scripts is disabled on this system"): the
default script policy is `Restricted`. The server then does not start, or `uv`
starts to build a new, empty environment. Open the window so that it is
allowed for this one window only:

```powershell
powershell -ExecutionPolicy Bypass     # a PowerShell that may run the project's own scripts; nothing is changed permanently
. .\env.ps1
uv run locserver-serve --panel --keep-incoming
```

Started by hand the server prints the same block: first "STARTING ...", and
"SERVER IS RUNNING" with the address only once it really answers.

One address is printed per network interface; with several (Ethernet, Wi-Fi,
virtual adapters) use the one in the same network as the phone. Interactive
API docs: <http://localhost:8077/docs>.

Quick check without a phone:

```powershell
curl.exe http://localhost:8077/health
curl.exe -F "image=@data\maps\tum_room\images\000404.jpg" -F "map_id=tum_room" http://localhost:8077/localize   # a mapping frame: must be "good"
uv run locserver-localize some_photo.jpg --map-id tum_room      # same thing without the server
```

## Monitoring panel

A page that shows, live, what the server and the phones are doing. It is served
by the server itself, so there is nothing to install or build: no Node, no
separate program, and nothing is loaded from the internet (it works on a PC
without internet access).

```powershell
uv run locserver-serve --panel                       # server + panel window in one command
uv run locserver-panel                               # panel window for a server that is already running
uv run locserver-panel --port 9000                   # ... on another port
uv run locserver-panel --url http://192.168.1.50:8077   # ... on another PC of the network
```

`locserver-panel` opens the page in an "app window" of Microsoft Edge or Google
Chrome (no tabs, no address bar); without either of them, or with `--tab`, it
opens a tab of the default browser. Or simply open `http://localhost:8077/ui`
in any browser. If the server does not answer, the command says so and how to
start it.

![The panel after a run of the simulated phone](panel/panel-overview.png)

| Block | What it shows |
|---|---|
| **Status strip** (under the title) | **Server is running** since when, the address to type into the phone (with a Copy button), how many phones with the app are connected right now, whether a map is being built (stage, percent, time left). When the server is stopped it turns red - **Server is not running** - keeps the last known state on the page and comes back by itself when the server is started again. Started with the double click, the window first shows a page "Server is starting…" that turns into the panel as soon as the server answers |
| **How it is used** (top strip) | the six steps of the scenario - connect the phone, scan the room, build the map, find the doorway, localise the phone, portal in place - each marked done / now / to do / needs attention, and one line "Next: ..." with what to do. Derived from what the server sees (requests, jobs, maps, localisations) and from the step the app reports. With several devices it follows the one selected in the device list |
| **Server** | name, version, GPU or CPU, GPU memory, processor, uptime, the addresses to type into the app (with a Copy button), the models, and whether the server ever stopped answering ("Stalls", see below) |
| **Devices** | every client that has contacted the server: name, address, last seen, the server's handling time, the round-trip time the app measured, the app's current step and tracking state, request and error counts. **online** while the last request is less than 10 s old, otherwise **lost** (with a Forget button). A client that does not send the device headers appears as "unnamed client" under its IP address. Click a row to filter the logs and the strip to that device |
| **Maps** and **Jobs** | the loaded maps (images, 3D points, room plan, where the portal comes from); the running build with its progress bar, step and time left; finished builds with their result, warnings and errors |
| **Room plan** | the selected map from above: walls with length, corners, door openings with their confidence, the portal anchor with an arrow into the room, the map's 3D points, the camera path of the scan, and where the phone was at the last successful localisation. `3D` tilts the view; drag to turn, wheel to zoom, hover for details. Without a room plan it shows the points and the camera path only |
| **3D room and door** (server 0.8.0) | `3D` shows the room's coloured 3D model (when the map has one) with the walls, the doorways, a 1 m floor grid and the door as a box of its true size; left-drag turns, right- or shift-drag moves, the wheel zooms, the ceiling is cut away (toggle). **Edit door** (or a click on the door) lets the staff drag the door over the floor, turn it (also "turn to the nearest wall"), set width and height, and **Save** it - the same `PUT /maps/{id}/anchors/portal` the staff phone uses, so every phone gets the moved door with its next `/localize`. A room without a door gets **Place door**. Maps built before server 0.8.0 show the plan instead |
| **Scan quality** (server 0.8.0) | the verdict on the selected room's scan - good / limited / rescan - with each reason, what to do differently and the numbers behind it (patch of floor, how far the phone looked down and up, repeated views, walls seen, frames in the map) |
| **Localizations** | the last 30 `/localize` requests: time, device, map, result (good / weak / failed), inliers, time taken, alignment state, portal source, reason of a failure |
| **Device log** | the events the app sends (`POST /devices/{id}/log`): app, connection, tracking, scan, upload, job, localisation, portal, errors. Filter by device and level; hover a line for its data. Every event is also appended to `work\device-logs\<device_id>.jsonl` |
| **Server requests** | every request with device, status and time; the periodic polls are hidden by default |

Everything refreshes once a second. The panel is read-only except for
"Forget" and the door editor; it keeps the last 2,000 events per device and the last 200
localisations in memory - after a restart of the server it starts empty (the
log files stay). The light or dark theme follows the system and can be
switched with the button at the top right. The address can carry start-up
choices: `/ui#view=3d&theme=dark&map=<map id>&device=<device id>`.

More pictures: [during a build](panel/panel-building.png) ·
[room plan in 3D](panel/panel-plan-3d.png) (the map of the whole test
sequence) · [dark theme](panel/panel-dark.png).

What the app has to send for the device list and the log is section 9 of
[`docs/api-v2.md`](api-v2.md): four HTTP headers on every request and
small batches of log events.

**Stalls.** Twice during development the server stopped answering for 13-17 s
and then went on as if nothing had happened; the cause was not found. Since
0.3.0 a watchdog notices when the server is silent for more than 2 s, writes
what every thread was doing at that moment to `work\stalls.log` and counts the
stalls in the panel's Server block. Disk writes were also moved out of the
places where they could hold up other requests. During the runs for this
guide: none - four runs of the simulator with three complete builds, about 40 minutes of server time, and the server always answered within 2 s..

**Verified:** by the tests (`tests/test_monitor.py`) and by watching the page
through complete runs of the simulated phone below. **Not verified:** a log
sent by the real app from a phone - how its events read in the panel is still
to be seen (the app's own PC-side client has sent batches; they were accepted).
A phone running an app version without the headers shows up as an "unnamed
client" with its requests only.

## Without a phone: the simulator

`scripts/simulate_phone.py` plays the phones - two of them, one per mode of the
app. It makes the same requests the app makes, in the same order, with files
of the same shape, so the server, the build, the room plan and the panel can
be watched end to end without a device:

```powershell
.\scripts\get_test_data.ps1                      # once: the public test sequence (782 MB)
uv run locserver-serve --panel                   # window 1
uv run python scripts\simulate_phone.py          # window 2: staff, then visitor - about 6 minutes
uv run python scripts\simulate_phone.py --role visitor                 # one more visit (1 minute)
uv run python scripts\simulate_phone.py --role visitor --device-id sim-visitor-2 --name "Second visitor"
uv run python scripts\simulate_phone.py --role staff --keep-map        # staff after an app restart: recognise the room, then place the door
uv run python scripts\simulate_phone.py --door suggested               # the staff accepts the doorway the server found (if it found one)
uv run python scripts\simulate_phone.py --vps-bridge                   # the staff also measures the bridge to a made-up second positioning service
uv run python scripts\simulate_phone.py --role visitor --find-room picture   # a visitor without Wi-Fi: the rooms are tried by how alike the pictures are
uv run python scripts\simulate_phone.py --role visitor --visitors 5          # five visitor phones at the same time, one door
```

What happens, and what you see in the panel:

**Staff phone** (`sim-staff-1`, role *staff*)

1. **Connect** - `/health` with the device headers; the device appears as *online*.
2. **Scan** - 10 s of "recording" (log events and the app step `scanning`; there is no camera).
3. **Upload** - `POST /maps/sim_room/recording` with `video.mp4`, `session.jsonl`,
   the room's name and the id of the AR session that recorded.
4. **Build** - polls `/jobs/{id}` once a second; the job bar moves through its seven steps.
5. **Room plan** - reads `/maps/sim_room/room` and `/portal`; the plan is drawn
   (on this short clip often with one wall or none - see the table below), and
   a doorway the server found is logged as a suggestion.
6. **The door** - the staff member "stands" where the recording ended and puts
   the door 1.5 m ahead on the floor, 0.9 x 2.0 m: `PUT /maps/sim_room/anchors/portal`
   with the pose in the AR session and that session's id. **No `/localize` is
   needed**: it is the session that recorded the room.

**Visitor phone** (`sim-visitor-1`, role *visitor* - it never scanned)

7. **Rooms** - `GET /maps`; it takes the room only if a staff member has placed
   its door (`portal_confirmed`), otherwise it stops with "ask a staff member".
   **Its first request does not name the room**: the server finds it, trying
   first the room whose Wi-Fi networks match the (made-up) ones this phone
   sends. `--find-room picture` sends none, `--find-room off` names the room.
8. **Localise** - up to six clips of 2.5 s (video + `session.jsonl`, as the app
   records them) go to `/localize`, as a *new* AR session that is turned by 35°
   and moved by about 1.5 m against the scan. The list fills, the phone marker
   moves on the plan.
9. **Door** - when the alignment is accepted, the staff's door comes back in
   this phone's own AR coordinates, with its size; the step becomes
   `portal_placed`, then `inside` for 20 s, and back out.

At the end it prints how far the server's alignment is from the offset the
script applied, and how far the door ends up from where the staff put it. It
is also the reference client for the device log (section 9 of the API
document) - `class Phone` in the script is the whole of it.

**What is real and what is not.** The files have the shape of the files a phone
writes (checked against captures of a Xiaomi 14 Ultra): H.264 frames stored in
the sensor's orientation with a 90-degree rotation tag, intrinsics for those
stored pixels, one pose line per frame for the camera of the upright picture,
33 / 67 ms between frames, `gravity` zero in the first pose line. The pictures
are a 10 s stretch of the public TUM `fr1_room` sequence (640 x 480, not
1920 x 1080) with the motion-capture ground truth in the role of the ARCore
poses; the clips for `/localize` use frames of the same walk that are not in
the uploaded recording (`--clips-from 1230` takes them from the end of the
sequence instead, when the camera comes back to where it started). So the
requests and the computation are real, the "phone" is not: no ARCore drift, no
hand-held motion blur at 1080p, no change of light between scan and visit.

Result on the development PC (GTX 1050 Ti), 2026-11-21:

| | Result |
|---|---|
| Recording | 188 frames in 9.97 s, 2.6 MB; upload 0.1 s |
| Build, three builds of the same recording | 226 / 225 / 246 s; 32 key frames in the map each time; 31 of 32 cameras within 10 cm of their recorded positions (median 2 cm); one reconstruction attempt each |
| Room plan | **differs between the builds.** First build: 2 walls (3.1 and 3.9 m), 1 corner, a closed-door candidate with confidence 0.51 - just above the 0.5 limit, so the portal came from the server (`source: "auto"`); whether there is a door at that place of the room is not known. Second and third build: no wall - both walls are seen over only 0.8-1.1 m of their height, the plan asks for 1.2 m. The server reports exactly that, and the simulator placed the portal by hand, as the app does |
| Localisation right after the scan (6 clips of the same walk, frames not in the recording) | 6 of 6 good in every run, 628-855 inliers, 1.5-3.2 s per clip. Alignment against the offset the script applied: 0.39 / 0.69 / 0.77 deg and 5.8 / 6.7 / 7.0 cm at the camera |
| Localisation from the end of the sequence (`--keep-map --clips-from 1230`, 2 clips fit) | 2 of 2 good, 497 and 719 inliers, 3.6-4.5 s per clip; 0.88 deg and 5.6 cm |
| **Two modes** (server 0.4.0, one more build of the same recording, 243 s): the staff phone saves the door right after the build | saved without any `/localize` (`alignment_used: "recording_session"`), 0.90 x 2.00 m |
| ...the visitor phone, a second device that never scanned | got 5 rooms, 2 of them with a staff door; 6 of 6 clips good; the door appeared after the first clip with its size; alignment 0.89 deg and 6.0 cm at the camera; **the door stands 8.6 cm from where the staff put it** |
| ...the staff phone after an app restart (`--role staff --keep-map`, another AR session) | one clip recognised the room (2.0 s, 712 inliers), then the door was saved through that session's alignment (`alignment_used: "session_alignment"`); a visitor afterwards: 6 of 6 clips good, 0.90 deg, 6.1 cm, the door 8.7 cm from the stored place |
| **Second way to find the room** (server 0.5.0, `--role both --keep-map --vps-bridge`; the service is made up, its map lies 40 m away and is turned by 70 deg): the staff phone, in a later AR session, measures the bridge from 8 moments | saved; the server's estimate 2.8 cm and 0.20 deg; **really 11.4 cm off at the door** - the error of that session's own alignment (one clip) is in the bridge and not in the estimate; the answer carries a warning that says so |
| ...a visitor gets the same door record both ways | through this server: 8.7 cm from where the staff put it; through the made-up service and the bridge: 11.5 cm |
| ...the same, measured **in the AR session that recorded the room** (one more build, 200 s) | the server's estimate 2.1 cm and 0.20 deg; really 1.1 cm off at the door; a visitor's door through the made-up service: 1.2 cm from where the staff put it (through this server: 7.1 cm) |
| **Which room** (server 0.6.0; five rooms on the server, two with a staff door - `sim_room` and `tum_room` are scans of the same real room): the visitor's first clip names no room and carries made-up Wi-Fi networks | the networks put `sim_room` first (score 0.53; nothing known for `tum_room`); found at the first try, 713 inliers, 0.75 s for the search |
| ...a second visitor without Wi-Fi (`--find-room picture`) | the picture led to `tum_room` first (841 inliers) - the other scan of the same real room, a correct recognition and still not the room of the visit: what the hint is for |
| **Five visitor phones at once** (server 0.7.0, `--visitors 5`, each its own AR session, six clips each) | all five got the door after 3.1 - 4.7 s; answer time median 2.8 s, longest 5.2 s; no failed request; door 5.4 - 7.0 cm from where the staff put it. Before the line was made fair (0.6.0): 4.2 - 11.2 s, median 7.5 s, longest 18.9 s |
| ...the same five while the server builds another room | all five got the door, but only after 21 - 23 s (the first answer waits for the card); afterwards 2.1 s median; no failed request |
| Server during these runs | no stall; no failed request |

## Connect a phone

The app finds the server either by an address you type or by "Find
automatically", which asks every address of the phone's own /24 network for
`GET /health` on port 8077 and accepts the one that answers with
`"service": "arportal-localization-server"`. For either to work:

1. **Same network.** PC and phone must be on the same Wi-Fi / LAN (the PC may
   be on cable if it is the same router). Mobile data on the phone does not
   reach the PC. Automatic search only covers the phone's own subnet; with a
   different subnet or a non-default port, type the address by hand
   (`http://<pc-ip>:<port>`).

2. **Test from the phone's browser** before blaming the app: open
   `http://<pc-ip>:8077/health` (the address from the server's banner). You
   must see a line of JSON starting with `{"status":"ok","service":"arportal-localization-server"`.
   If the page does not load, the problem is the network or the firewall, not
   the app.

3. **Windows Firewall.** Windows drops unsolicited inbound connections. The
   server never changes system settings itself; run this once in an
   *administrator* PowerShell (replace 8077 if you use another port):

   ```powershell
   New-NetFirewallRule -DisplayName "AR Portal localization server (TCP 8077)" -Direction Inbound -Protocol TCP -LocalPort 8077 -Action Allow -Profile Any -RemoteAddress LocalSubnet
   ```

   and to remove it again:

   ```powershell
   Remove-NetFirewallRule -DisplayName "AR Portal localization server (TCP 8077)"
   ```

   Why `-Profile Any`: Windows classifies every network as *Private* or
   *Public*, and new Wi-Fi networks (and many wired ones) are *Public* by
   default. A rule limited to `-Profile Private` silently does nothing on a
   network Windows considers Public — a common reason for "it worked at home
   but not here". `-Profile Any` works for both, while
   `-RemoteAddress LocalSubnet` still restricts access to devices on the same
   local network, so the port is not opened to the internet side. (Switching
   the network to Private in Windows settings is an alternative, not a
   requirement.)

   Two traps: if Windows once showed its "allow Python to communicate on these
   networks?" prompt and it was cancelled, it created a **block** rule for
   `python.exe`, and a block rule wins over every allow rule; conversely, if it
   was accepted, a broad allow rule for `python.exe` already exists and no port
   rule is needed. `locserver-doctor` reports both cases.

4. **Let the doctor look.** `uv run locserver-doctor` (about 10 s, changes
   nothing) lists the PC's LAN addresses, whether the server is listening and
   on which interface, the network profile of each active connection, whether
   an inbound firewall rule covers the port, and prints the exact command for
   whatever is missing:

   ```
   [info] LAN address: http://192.168.1.50:8077   (Wi-Fi)
   [ OK ] Server "MY-PC" is running on port 8077 (version 0.8.0, API v1, maps: room).
   [info] Network "CampusNet" on Wi-Fi: profile Public
   [FIX ] No firewall rule lets inbound TCP 8077 through on Public networks, ...
              New-NetFirewallRule -DisplayName "AR Portal localization server (TCP 8077)" ...
   ```

5. **Client isolation.** Guest, hotel, dormitory and many university networks
   (including eduroam-style ones) forbid devices from talking to each other
   ("AP / client isolation"). Then everything on the PC is correct, the phone's
   browser still cannot open `/health`, and no setting on the PC can fix it.
   Workaround: turn on the phone's **hotspot** and connect the PC to it — the
   two are then on a private network of their own (the server prints a new
   address; the hotspot only carries the local traffic, mobile data is not
   needed for the localisation itself). A small travel router works too.

6. **Trusted networks only.** The server has **no authentication and no
   encryption**: anyone on the same network can query it, read map metadata
   and change or delete anchors. Run it on a home network, a hotspot or a lab
   network you trust, stop it when you are done, and never forward the port to
   the internet.

7. **Android and plain HTTP.** Release builds of an Android app refuse
   `http://` connections unless cleartext traffic is allowed for the server's
   address (see "How the mobile app is expected to call it").
