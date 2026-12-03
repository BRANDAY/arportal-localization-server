# AR Portal localisation server

![The room is the marker: scan a room once, the server builds its 3D map, then recognises any phone in the room and says where the door is](docs/images/overview.png)

A self-hosted server that **recognises a previously scanned room from a phone's camera** and tells an AR app
where a virtual doorway belongs, so that the door appears at the same real-world place in every session -
without markers, QR codes, GPS or a paid cloud service. It runs on a Windows PC in the same Wi-Fi as the phones.

It is the server of [Markerless AR-to-VR Portal](https://github.com/BRANDAY/markerless-ar-vr-portal), an Android
app (React Native, ViroReact, ARCore) made for a university assignment at FESB; that repository includes this one
as a submodule. The server also runs on its own, and any client that speaks its HTTP API can use it.

**Python 3.13 · FastAPI · ALIKED + LightGlue · COLMAP (`pycolmap`) · PyTorch, CUDA or CPU · Apache-2.0 · version 0.8.0**

## Quick start

On a Windows PC with [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/):

```powershell
git clone https://github.com/BRANDAY/arportal-localization-server.git
cd arportal-localization-server
uv sync          # Python 3.13 and every package: about 3 GB to download, 10 GB on disk
```

1. **Start the server.** Double-click `Start AR Portal Server.cmd`. Its window says *SERVER IS RUNNING* and shows
   the address to type into the app, and the monitoring panel opens. From a terminal: `uv run locserver-serve --panel`.
2. **Scan a room.** In the app's staff mode, walk round the room for 1-2 minutes with the door opening in view and
   upload the recording. The server builds the map - about 20 minutes for a two-minute walk on a 4 GB graphics
   card - and the panel shows the progress.
3. **Place the door** in the app and save it. From then on, every phone that opens the app in that room gets the
   door back in the same place.

No phone at hand? `.\scripts\get_test_data.ps1` fetches a public test sequence, and
`uv run python scripts\simulate_phone.py` plays the whole scenario with two simulated phones.
The phone cannot connect? `uv run locserver-doctor` says why and prints the fix.
Everything in detail: the [user guide](docs/guide.md).

## How it works

To find a phone, the server follows the "hierarchical localisation" recipe. It retrieves the map images most like
the phone's picture (VLAD over ALIKED keypoints), matches keypoints with LightGlue, and computes the camera pose
against the map's 3D points (PnP + RANSAC in COLMAP). The phone also sends its ARCore camera poses, so the server
can align the whole map with that phone's AR world and return the stored door in the phone's own coordinates.

The diagrams below follow the [C4 model](https://c4model.com/): each level zooms into the one before it.
Level 4, the code itself, is in [`src/locserver`](src/locserver).

### Level 1 · System context

Who uses the server and what it talks to.

![C4 level 1: a staff member and a visitor use the AR Portal app; the app talks to the localisation server over HTTP on the local Wi-Fi; the staff member also watches the server in its monitoring panel](docs/images/c4-context.png)

### Level 2 · Containers

What runs, and where the data lives.

![C4 level 2: the HTTP API, the monitoring panel and the build worker; the map store and the incoming archive are folders on disk](docs/images/c4-containers.png)

| Container | Technology | What it does |
|---|---|---|
| **HTTP API** | FastAPI, Uvicorn - `locserver-serve` | Localises clips on the graphics card one at a time; serves maps, rooms, doors and build jobs |
| **Monitoring panel** | HTML + JavaScript at `/ui`, in its own desktop window | Connected phones, requests, localisations, builds; the room plan and the room in 3D; moving the door |
| **Build worker** | a separate Python process per job | Turns an uploaded recording into a map, a room plan and a 3D model of the room |
| **Map store** | folders under `data/maps/` | Per room: keypoints, 3D points, cameras, the door, the plan, the 3D model |
| **Incoming archive** | the folder given by `--keep-incoming` | Every clip and recording a phone sent, with the answer; `localizations.csv` for a report |

Command-line tools for work without the app: `locserver-build-map` builds a map from a video, an image folder or a
recording; `locserver-localize` localises one image; `locserver-evaluate` measures accuracy; `locserver-doctor`
checks the network.

### Level 3 · Components

The modules of `src/locserver`, and how a clip and a recording move through them.

![C4 level 3: in the HTTP API a clip goes Routes, Which room?, Localiser, Alignment and back to the app; in the build worker a recording goes Job runner, Capture readers, Map builder, Room plan, 3D model and verdict](docs/images/c4-components.png)

## Documentation

| Document | What is in it |
|---|---|
| [User guide](docs/guide.md) | The full quick start, setup on Windows, running the server, the monitoring panel, connecting a phone, the phone simulator |
| [Maps and room plans](docs/maps.md) | Building a map, the room plan and doorway detection, advice on recording a room |
| [API v1](docs/api.md) | Endpoints, the quality verdict, alignment with the AR session, coordinate conventions, how the app calls the server |
| [API v2](docs/api-v2.md) | Uploads and build jobs, rooms and doors, staff and visitor modes, several phones at once, the room in 3D |
| [Evaluation](docs/evaluation.md) | How accuracy and speed are measured, and the numbers measured so far |
| [Pipeline, stack and licences](docs/pipeline.md) | Every part with its licence, graphics card support, what is downloaded |
| [Limitations](docs/limitations.md) | What is not verified, and the known weak points |
| [First run with a phone](docs/first-phone-run.md) | A checklist for the first real recording |

The results of the runs with a real phone and a real room (21-23 November 2026) are in the app repository's
[assignment report](https://github.com/BRANDAY/markerless-ar-vr-portal/blob/main/docs/reports/professor-report.pdf).

## Limitations in short

- **A trusted local network only:** no authentication and no TLS; any device on the network can change a door.
- **One graphics card, one request at a time:** meant for about five phones looking at one door, not fifty. Do not
  build a map while visitors are localising. Without a graphics card everything runs on the CPU, slowly.
- **Rooms, not buildings:** a flat floor and vertical walls, one room per map. Blank or reflective walls, other
  lighting and moved furniture make recognition weaker.
- **Not measured yet:** the accuracy of the door's position against a tape measure.

The full list is in [Limitations](docs/limitations.md).

## Licence

Apache-2.0. Every model and library it uses has a permissive licence; SuperPoint and SuperGlue, which are
non-commercial, are not used. See [Pipeline, stack and licences](docs/pipeline.md).
