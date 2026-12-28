# sidewalk-zone-monitor

> Academic computer-vision prototype for webcam-based detection and tracking of
> vehicles in user-defined sidewalk zones using YOLOv8. Produces a duration-based
> occupancy indicator for human review; it is not a legal-violation classifier.

## Overview

This project explores using computer vision to monitor objects in a user-marked
sidewalk area. It currently runs locally from a laptop or external webcam and
displays detections in a desktop application. It is an academic prototype, not an
automated enforcement system.

## Objectives

- Experiment with YOLOv8 object detection and tracking on a local webcam.
- Let an operator draw a polygon over the sidewalk area in the camera preview.
- Show a duration-based occupancy indication for selected tracked vehicles.
- Keep any interpretation or enforcement decision with a human reviewer.

## Implemented features

- Tkinter desktop panel with a live OpenCV camera preview.
- Select a local camera by integer index, such as `0` or `1`.
- Load Ultralytics YOLO weights and adjust confidence, IoU, and inference size.
- Filter detections for `person`, `car`, and `motorcycle` when the selected model
  provides those class names.
- Draw and save a polygonal monitoring zone.
- Use YOLO tracking IDs to time how long a selected vehicle track remains in the
  polygon. A car or motorcycle tracked there for **more than 60 seconds** is
  labelled as a possible parking/occupancy indication.
- Display annotated frames, inference FPS, detected-object count, and indication
  count.

The app also recognizes several possible cart class names (`cart`, `hand cart`,
`handcart`, `push cart`, `pushcart`, `trolley`, and `gerobak`) if a selected custom
model defines one. The default `yolov8n.pt` model does not define a cart class, so
cart detection is not available with the default weights.

## How it works

```text
Local webcam
    -> OpenCV frame capture
    -> Ultralytics YOLO detection and tracking
    -> selected class filter
    -> bottom-center point checked against sidewalk polygon
    -> elapsed-in-zone indication after 60 seconds
    -> annotated live preview for human review
```

The TrackTrack Kalman prediction uses the elapsed time between processed frames,
scaled by the webcam's reported frame rate. If the webcam does not report a
valid frame rate, the app uses a 30 FPS reference and displays that fallback in
its status message.

The polygon is stored as normalized coordinates in `sidewalk_zone.json` next to
the application script. The timer starts when a tracked vehicle is first observed
inside the polygon. The app does **not** measure whether the vehicle is stationary:
a vehicle that continues moving inside the zone can also reach the threshold.
Track IDs may also change when objects are occluded or tracking is lost.

## Project files

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── kalman_tracking.py
├── webcam_detection.py
├── tests/
│   └── test_kalman_tracking.py
├── sidewalk_zone.json  # local camera configuration; generated/saved by the app
└── yolov8n.pt          # local model weights; obtained separately
```

`sidewalk_zone.json` and model weights are local runtime files and are excluded
from Git. The app can start without a zone file; create and save a zone from the
GUI. Python environments, bytecode caches, camera footage, screenshots, and
generated output are also excluded.

## Requirements and installation

- Python 3.14.8 is the interpreter version present in the development workspace.
  Other Python versions have not been verified for this project.
- A working local webcam and permission to access it.
- Tkinter, which is included with many Python installations; ensure the Python
  installation has its Tcl/Tk components.
- The packages listed in `requirements.txt`.
- Internet access on first use if the requested model weights are not present
  locally.

On Windows PowerShell, from the project directory:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell activation is unavailable, run the environment's interpreter
directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the application

Run with the external webcam at index `1`:

```powershell
python webcam_detection.py --camera 1
```

The default camera index is `0`. You can choose a model file at launch or from
the GUI:

```powershell
python webcam_detection.py --camera 1 --model custom.pt
```

When the default `yolov8n.pt` file is absent, Ultralytics can download the
requested pretrained model on first use. The local model file is not tracked by
this repository. See [Model source and provenance](#model-source-and-provenance).

Press **Mulai** to start detection and **Hentikan** to stop. Changing the camera
or model in the panel takes effect the next time **Mulai** is pressed. Detection
filters and inference settings can be adjusted while running.

## Configure a sidewalk zone

1. Start the selected webcam with **Mulai** and wait for the live preview.
2. Select **Gambar zona**.
3. Click at least three boundary points around the sidewalk area in the preview.
4. Select **Simpan poligon**.
5. The polygon appears over the preview and is saved to `sidewalk_zone.json`.

The zone is a single camera-view polygon, not a map or a calibrated real-world
area. It is reused for every camera index; redraw it if the camera, viewpoint, or
framing changes. Keep this local file out of public commits if its geometry or
view could reveal private or operational information.

The 60-second threshold is currently fixed in the application. An indication
means only that the tracker kept the object in the configured zone for that
duration. It does not establish that the object stopped, that the area is legally
a sidewalk, or that a violation occurred.

## Model source and provenance

The default model is the Ultralytics YOLOv8 nano detection model. The checked
local `yolov8n.pt` file is 6,549,796 bytes, and loading it in the current
environment exposed the 80 COCO class names, including `person`, `car`, and
`motorcycle`. The standard COCO-pretrained model does not include `cart` or a
class for street vending.

Ultralytics documents YOLOv8 model variants and first-use model loading in its
[YOLOv8 documentation](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolov8.md).
The official [Ultralytics Assets repository](https://github.com/ultralytics/assets)
hosts pretrained model assets. For example, the
[v8.3.0 release](https://github.com/ultralytics/assets/releases/tag/v8.3.0)
contains the [yolov8n.pt release asset](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt).
The app's standard Ultralytics model-loading path can retrieve weights when they
are absent locally.

The original download URL for the local file in this workspace is unknown. Its
presence, filename, and size do not prove that it is byte-for-byte identical to
an official release; this local file has not been compared against an official
release or verified by checksum. Therefore the local weights remain excluded
from this repository. A model
downloaded from an official source is still subject to its own licensing terms;
the source link alone should not be treated as permission to redistribute it.

## Privacy and data handling

- The current application reads live local camera frames and does not save video,
  screenshots, or detection history.
- The polygon configuration is saved locally and can disclose camera-specific
  monitoring geometry.
- Do not commit CCTV/webcam footage, screenshots, credentials, private camera
  URLs, local model files, or a private zone configuration.
- `.gitignore` helps prevent accidental additions but is not a substitute for
  reviewing staged files before publishing.

## Limitations

- Only local webcam indices are supported. IP cameras and RTSP streams are not
  implemented.
- The default model detects its trained object classes; it does not identify
  street vendors, carts, sidewalk boundaries, or legal violations.
- The app filters for `person`, `car`, and `motorcycle`; other COCO classes such
  as `truck` and `bicycle` are not currently selected or mapped as parking
  targets.
- The elapsed-in-zone timer measures track duration, not whether an object is
  parked or stationary.
- Occlusion, camera movement, poor lighting, and tracking-ID changes can affect
  indications. No accuracy or performance benchmark has been established for
  this project.
- There is no event export, alert persistence, multi-camera zone management, or
  recording feature.
- A human must verify any indication before drawing a conclusion or taking
  action.

## Potential future work

These are ideas, not implemented features:

- Add IP-camera and RTSP stream input.
- Track motion/stationarity separately from time spent in a zone.
- Support per-camera zone configurations and zone calibration.
- Train or evaluate a properly licensed custom model for carts or other project
  targets, with documented dataset sources and permissions.
- Add reviewable event history and reporting with explicit retention and privacy
  controls.
- Evaluate the system on an appropriately authorized, documented dataset and
  report measured results.

## Dependencies and licensing status

The current direct runtime dependencies are pinned in `requirements.txt`.
Ultralytics also installs transitive packages; the active dependency graph in
the development environment contained 40 distributions when the tracking
backend was included. This is an environment snapshot, not a complete,
platform-independent software bill of materials. Some package metadata does not
state a license clearly, and bundled third-party notices must be retained when
redistributing those packages.

The installed Ultralytics package identifies itself as **AGPL-3.0**. Ultralytics
states that YOLOv8 software/models are available under AGPL-3.0 or an Enterprise
license and describes fully open academic research as a use case for AGPL-3.0.
Review the current [Ultralytics licensing guidance](https://www.ultralytics.com/license),
the [Ultralytics source license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE),
and the [YOLOv8 model documentation](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolov8.md).
The AGPL-3.0 route is copyleft: distribution of a covered work comes with license,
copyright/notice, and corresponding-source obligations. Section 13 also addresses
modified versions that let users interact with them remotely over a network. Read
the [AGPL-3.0 text](https://www.gnu.org/licenses/agpl-3.0.en.html) and obtain
appropriate institutional or legal guidance before choosing a repository license.

The direct dependency distributions currently identify these licenses:

| Dependency | Observed version | License information in installed distribution |
| --- | ---: | --- |
| Ultralytics | 8.4.225 | AGPL-3.0 |
| OpenCV Python | 5.1.0.95 | Apache-2.0 package metadata; the wheel also contains separate license and third-party notices |
| Pillow | 13.0.0 | MIT-CMU |
| NumPy | 2.5.5 | BSD-3-Clause |
| lap (tracking backend) | 0.5.14 | BSD-2-Clause |

These are observations from the current environment, not a legal compatibility
determination. The installed transitive tree also includes packages with
different licenses, including AGPL-3.0 `ultralytics-thop`; some distributions
do not provide a clear license field and require checking their bundled notices.
The pins in `requirements.txt` constrain direct dependencies but do not lock all
transitive packages. A complete distribution review should generate and inspect
a software bill of materials for the actual target environment and retain
required third-party notices.

The Ultralytics documentation identifies the pretrained detection models as
COCO-trained. COCO's terms distinguish its annotations (CC BY 4.0) from images,
whose copyright and use remain subject to the source image providers' terms:
see the [COCO Terms of Use](https://cocodataset.org/dataset/termsofuse.htm).
Those dataset terms do not by themselves establish the redistribution rights
for this exact local model file.

**This project has no selected repository license yet.** The project source was
reported as developed for this project, but ownership and any university,
supervisor, grant, or co-author requirements have not been verified. No
university or institution was identified for a policy check. The exact local
weight provenance is also unverified, and the complete direct/transitive
dependency licensing and notice obligations still need a formal review. Do not
assume MIT or redistribute model weights based only on their availability.
Before selecting a project license, confirm institutional ownership rules and
review the applicable licenses and notices for the exact dependencies and model
artifact. This summary is not legal advice.

## Acknowledgments

- [Ultralytics](https://github.com/ultralytics) for the YOLO framework, model
  documentation, and official model asset distribution.
- [COCO](https://cocodataset.org/) as the dataset identified by Ultralytics for
  the standard pretrained detection model.
