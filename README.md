# VisionFoundry

Turn a short video or a set of photos of one object into a labelled synthetic image
dataset, entirely on your own machine.

Film the object from every side and upload the capture. VisionFoundry estimates the camera
poses with COLMAP, trains a 3D Gaussian Splatting model with Brush, and separates the
object from its surroundings. Once you accept the reconstruction, it renders the object
from new viewpoints in the browser, labels each image with a box and a mask, and exports
the result in COCO format.

## Setup

Requires Python 3.11+, Node.js, FFmpeg and COLMAP (`brew install ffmpeg colmap` on macOS).

Training uses [Brush](https://github.com/ArthurBrussee/brush) 0.3.0. Download `brush-app`
for your platform from its releases page and unpack it into `tools/brush/`, so that
`tools/brush/<archive name>/brush_app` exists. On macOS, clear the download quarantine:
`xattr -d com.apple.quarantine tools/brush/*/brush_app`.

```sh
(cd backend && python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt)
(cd frontend && npm install)
```

## Run

In two terminals:

```sh
make backend
make frontend
```

Then open http://localhost:5173.

A reconstruction can also be run without the interface, while the service is stopped:

```sh
cd backend && .venv/bin/python -m app.cli --video /path/to/orbit.mov
```

## Test

```sh
cd backend
.venv/bin/python -m pytest -q -m 'not integration'    # fast, no external tools
.venv/bin/python -m pytest -q                         # also runs FFmpeg, COLMAP and Brush
```
