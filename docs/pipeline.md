# Pipeline, stack and licences

What the localisation pipeline is made of, the licences of every part, the graphics card support, and what is downloaded. Back to the [README](../README.md).

## Pipeline at a glance

```
            ONCE (offline)                                EVERY APP SESSION (online)

 room video / images / AR recording            phone: camera image (+ its AR camera pose)
              │                                              │  HTTP POST /localize
              ▼                                              ▼
   ┌────────────────────┐                      ┌──────────────────────────────┐
   │  locserver-build-  │                      │  locserver-serve  (FastAPI)  │
   │  map (CLI)         │                      │                              │
   │                    │                      │  ALIKED keypoints            │
   │  frame selection   │                      │  VLAD retrieval: top-k map   │
   │  (subsample, blur) │                      │    images                    │
   │  ALIKED keypoints  │      map directory   │  LightGlue 2D-2D matches     │
   │  LightGlue matches │ ───────────────────► │    -> 2D-3D correspondences  │
   │  COLMAP SfM        │   features.npz       │  PnP + RANSAC (COLMAP)       │
   │  (+ metric scale   │   map.json           │    -> camera pose in the map │
   │   if AR poses)     │   anchors.json       │  + AR camera pose            │
   └────────────────────┘                      │    -> T_arworld_from_map     │
                                               │    -> anchor "portal" in AR  │
                                               │       world (pos + Euler)    │
                                               └──────────────────────────────┘
```

## Stack and licences

The pipeline is the "hierarchical localisation" recipe (retrieve similar map
images → match local features → PnP), built from these parts:

| Part | What | Licence | Source |
|---|---|---|---|
| ALIKED (`aliked-n16`) | learned keypoints + 128-d descriptors | BSD-3-Clause | <https://github.com/Shiaoming/ALIKED> |
| LightGlue (ALIKED weights) | learned feature matcher | Apache-2.0 | <https://github.com/cvg/LightGlue> |
| COLMAP via `pycolmap` 4.2 | SfM (mapping), PnP + RANSAC (localisation) | BSD-3-Clause | <https://github.com/colmap/colmap> |
| VLAD over ALIKED descriptors | global descriptor for retrieval (own code, codebook trained on the map) | — (this project) | `src/locserver/features.py` |
| PyTorch 2.14.1 + cu126 | inference | BSD-3-Clause | <https://pytorch.org> |
| FastAPI / Uvicorn | HTTP API | MIT / BSD-3-Clause | |
| OpenCV | image and video decoding | Apache-2.0 | |
| Depth Anything V2 **Small** | dense depth of key frames, for the room plan only | Apache-2.0 (the Base/Large variants are non-commercial and are not used) | <https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf> |
| Grounding DINO **tiny** | door boxes in key frames, for the room plan only | Apache-2.0 | <https://huggingface.co/IDEA-Research/grounding-dino-tiny> |
| Hugging Face `transformers` | runs the two models above | Apache-2.0 | <https://github.com/huggingface/transformers> |

No SuperGlue and no SuperPoint are used (both are non-commercial); every
component above is permissively licensed. This project itself: Apache-2.0.

**Why not `hloc` itself.** `hloc` (cvg/Hierarchical-Localization) was checked
first: its `main` branch does *resolve* for Python 3.13 on Windows together
with `pycolmap` 4.2.1 (`uv pip compile`, 2026-11-20), but it was not adopted:

* it is a batch toolbox built around HDF5 feature files and text pair lists; a
  server needs one in-memory query in ~1 s without touching the disk;
* its last changelog entry is from 2023 and `pycolmap` 4.x changed the database
  and pose APIs (rigs/frames), so each `hloc` code path would have had to be
  verified separately anyway;
* it pulls extra dependencies (h5py, gdown, plotly, kornia, third-party
  submodules such as NetVLAD weights from mirrors) that are not needed here.

So the same recipe is implemented directly on LightGlue + `pycolmap` (about
1,500 lines), which also keeps every step testable.

**Retrieval.** For a single room a heavy global-descriptor network is not
needed. The server aggregates the ALIKED descriptors of an image into a VLAD
vector (32 clusters × 128 d, codebook fitted on the map). No extra model, no
extra download, no extra licence.

### GPU support

The development PC has a GTX 1050 Ti (Pascal, 4 GB). Current PyTorch CUDA
builds (cu128 and newer) no longer contain kernels for Pascal cards. The last
official Windows wheels that do are the **CUDA 12.6** builds, and the last
PyTorch release shipping them is **2.14.1** (2.15 dropped cu126). The project
therefore pins `torch==2.14.1` from the `cu126` index; `torch.cuda.get_arch_list()`
reports `sm_61` and inference runs on the card. On a machine without a usable
GPU everything falls back to CPU automatically (`--device cpu` forces it).

## Downloads

Everything was fetched from the official sources; nothing else is downloaded at
run time.

| What | Source | Size | Where |
|---|---|---|---|
| Python packages (PyPI): pycolmap 4.2.1, opencv-python 5.1.0, numpy, fastapi, uvicorn, python-multipart, kornia, …; dev: pytest, httpx, scipy, imageio-ffmpeg (bundles an ffmpeg binary, used by tests only) | <https://pypi.org> | together with torch: 4.5 GB installed, 4.9 GB cache | the virtual environment and uv's cache |
| torch 2.14.1+cu126, torchvision 0.29.1+cu126 | <https://download.pytorch.org/whl/cu126> | the bulk of the above | same |
| LightGlue (code, commit `5a650c4`) | <https://github.com/cvg/LightGlue> | < 1 MB | same |
| ALIKED weights `aliked-n16.pth` | <https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth> | 2.6 MB | `TORCH_HOME\hub\checkpoints` (default `%USERPROFILE%\.cache\torch`) |
| LightGlue weights `aliked_lightglue.pth` (v0.1_arxiv) | <https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth> | 45.4 MB | same |
| `transformers` (PyPI) with `tokenizers`, `huggingface_hub`, `safetensors` | <https://pypi.org> | ~60 MB | the virtual environment |
| Depth Anything V2 Small weights (`model.safetensors` + config) | <https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf> | 95 MB | `HF_HOME` (default `%USERPROFILE%\.cache\huggingface`) |
| Grounding DINO tiny weights (`model.safetensors` + config, tokenizer) | <https://huggingface.co/IDEA-Research/grounding-dino-tiny> | 657 MB | same |
| Test data: TUM RGB-D `freiburg1_room` (CC BY 4.0), RGB + ground truth extracted, depth skipped (for the room-plan check extract it too: `tar -xzf fr1_room.tgz rgbd_dataset_freiburg1_room/depth rgbd_dataset_freiburg1_room/depth.txt`) | <https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz> | 782 MB archive, 0.56 GB extracted (`scripts\get_test_data.ps1`) | `data\datasets\tum_fr1_room` |

The test sequence is from: J. Sturm et al., "A Benchmark for the Evaluation of
RGB-D SLAM Systems", IROS 2012.
