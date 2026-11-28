# PolyGuard

One camera in, any number of AI detectors on top, each with its own on/off switch.
Runs entirely on your own computer; video never leaves your network.

Adding a detector is plug and play: **drop its `.pt` file onto the dashboard**.
PolyGuard works out what kind of model it is and gives it a switch.

## 1. Install (once)

Python 3.9 or newer.

```
cd polyguard
pip install -r requirements.txt
```

NVIDIA GPU: install the CUDA build of PyTorch from pytorch.org *before* the line
above, otherwise PyTorch runs on the CPU (works, but slower).

## 2. Start

```
python app.py
```

(Windows: double-click `start_windows.bat`.) The dashboard opens at
http://127.0.0.1:8000.

## 3. Add detectors

### The four report detectors
Name the files exactly like this so they go into their own cards:

| File | Card | Model in the report |
|---|---|---|
| `fire.pt` (+ `fire.txt` class names) | Fire Detection | ResNet-50 Faster R-CNN, 4 classes |
| `package.pt` | Package Drop Detection | ResNet-50 Faster R-CNN, 1 class |
| `violence.pt` | Violence Detection | EfficientNet-B0 classifier, NonViolence / Violence |
| `shoplifting.pt` or `theftguard.pt` | Shoplifting (TheftGuard) | TorchScript clip model, ResNet18 + MLP over 16 frames, returns the chance of shoplifting |

Uploading a file with one of these names fills that card, or replaces the model
already in it. A file with any other name (for example `388b227c-violence.pt`)
becomes a new, separate card. A clip model whose frame count or image size is
not standard can carry a `shoplifting.clip.json` next to it, for example
`{"frames": 16, "size": 224}`. TheftGuard needs no such file: it carries its own
preprocessing and is recognised automatically.

### Any other model

Any of these works, while PolyGuard is running:

- drag one or more `.pt` files onto the dashboard page
- press **Add detector** and pick the files
- copy the files into the `models/` folder (they appear within a few seconds)

Each file becomes a card named after the file, switched on straight away so you
can see that it loads. The card shows what the file was recognised as.

Four slots are built in. Give the file the slot's name and it lands there:

| File | Slot | Notes |
|---|---|---|
| `models/fire.pt` | Fire Detection | starts with only the fire class selected |
| `models/package.pt` | Package Drop Detection | |
| `models/violence.pt` | Violence Detection | |

### Which files are understood

| Kind of file | How it is recognised |
|---|---|
| Ultralytics YOLO `.pt` (detection, segmentation, classification) | by its contents; class names come with the file |
| torchvision detector weights: Faster R-CNN, Mask R-CNN, RetinaNet, FCOS, SSD300, SSDlite | by layer names; number of classes read from the file |
| torchvision classifier weights: ResNet, MobileNet, EfficientNet, DenseNet, VGG, ConvNeXt, ShuffleNet, RegNet, ViT, Swin, with the standard or a custom Linear head | by layer names |
| TorchScript export of any image classifier or torchvision-style detector | carries its own architecture |
| TorchScript export of a **clip model** (takes a stack of frames, e.g. 1 x 16 x 3 x 224 x 224: CNN+GRU, CNN+Transformer, R(2+1)D, ResNet18 features + MLP/LSTM/GRU/1D-CNN) | tried automatically; PolyGuard keeps the newest frames and feeds the model 16 of them spread over the last 2 seconds. See `FOR_TEAMMATES.txt` section 6 |
| Ultralytics YOLO **pose** model (e.g. `yolo11n-pose.pt`) | becomes a **fall detector** automatically: it follows each person and alerts when someone who was standing is lying down for 1.5 s (changeable on the card) |

Not supported: models that need several frames but are not saved as one TorchScript file (the
part before and after the frames must be inside the file), whole
models pickled from custom code, original-YOLOv5-repo checkpoints, and
non-PyTorch formats. The card says which case applies. `FOR_TEAMMATES.txt`
explains to whoever trained a model how to save it so that it always loads.

Weights and TorchScript files are opened in a mode that cannot run code from
the file. Ultralytics YOLO files can contain code: only use ones you trust.

### Choosing when to alert
Each card has an **Alert when** menu: *seen*, *stays N s*, *at least N*. A model
says what is in the frame; this menu says when that matters. Pose models become
a fall detector automatically, and YOLO TorchScript exports are accepted.

### Things to check once per new detector (Settings on the card)

- **Detect**: the classes of the model. Only the highlighted ones are shown and
  raise alerts; the others are ignored completely.
- **Class names**: files other than YOLO do not contain names, so PolyGuard
  guesses (`normal` / the detector's name). Type the real names under Advanced,
  or put a text file with the same name as the model next to it (one class per
  line). For a two-class model, **Swap** fixes alerts that come the wrong way round.
- **Image size**: classifiers are fed 224 x 224 unless you set another size.
- **Rename** and **Remove** are under Advanced too. Removing moves the file to
  `models/_removed`; nothing is deleted.

## 4. Connect the camera

Type the source in the box under the video and press **Connect camera**:

| Source | Example |
|---|---|
| CCTV / IP camera (RTSP) | `rtsp://admin:password@192.168.1.64:554/Streaming/Channels/102` |
| Laptop / USB webcam | `0` |
| Recorded video | press **Use a video file**, or drop the video onto the page |

The RTSP path after the IP address depends on the brand. Common ones:

- Hikvision and many DVR/NVRs: `/Streaming/Channels/101` (main stream), `/102` (sub stream)
- Dahua: `/cam/realmonitor?channel=1&subtype=0` (main), `subtype=1` (sub)
- TP-Link Tapo: `/stream1` (main), `/stream2` (sub)

Use the **sub stream** when you can: it is lighter and detection is just as good.
If the address works in VLC (Media > Open Network Stream), it works here.

## 5. Use it

- **Switch** on a card turns that detector on or off, live. A detector that is
  off is not loaded and costs nothing.
- **Confidence**: raise it if you get false alarms, lower it if things are missed.
- **Zone**: press *Draw zone*, click the corners on the video, *Save zone*. The
  detector then only reacts inside that area.
- **Alerts** on the right show every event with time, class, confidence and a snapshot.

Settings changed in the dashboard are remembered in `data/state.json` (this
includes the camera address you typed).

## How it is built

```
app.py                     web server + API (FastAPI)
config.yaml                camera, server and the built-in slots
static/index.html          dashboard (no internet resources)
polyguard/
  camera.py                camera layer: RTSP / webcam / file, auto-reconnect
  pipeline.py              runs only the enabled modules on the newest frame
  events.py                event manager: cooldown, snapshots, events.jsonl
  draw.py                  boxes, zones and alert banner on the video
  store.py                 config, saved dashboard settings, models/ folder scan
  modules/
    base.py                DetectionModule: the interface every module follows
    sniff.py               identifies a .pt file without loading it
    backends.py            opens the file: YOLO / plain PyTorch / TorchScript
    archs.py               rebuilds a torchvision network from weights alone
    model_module.py        the module for any .pt model
    __init__.py            module registry
models/                    your .pt files
data/                      events.jsonl, snapshots/, videos/, state.json
```

The camera layer and the intelligence layer do not know about each other: the
camera thread only publishes the newest frame, and each module only receives a
frame and returns detections.

### Adding a different kind of module

For something that is not an image model (for example baby-cry audio), create
a class in `polyguard/modules/` that extends `DetectionModule` and implements
`load()` and `infer(frame)`, register it in `polyguard/modules/__init__.py`,
and add an entry with that `type` in `config.yaml`.

### Data for the evaluation chapter

`data/events.jsonl` has one JSON line per alert (time, module, class, confidence,
snapshot, camera). Each card shows the inference time per frame, and the header
shows analysed frames per second, so you can compare whole-frame against
zone-restricted runs on the same test video.

## Troubleshooting

- **NO SIGNAL**: wrong address, username or password, or the camera has RTSP
  switched off. Test the address in VLC.
- **Could not load model**: the message on the card says why. For weights that
  are not recognised, see `FOR_TEAMMATES.txt`. For YOLO files trained with a newer
  Ultralytics: `pip install -U ultralytics`.
- **Alerts on the wrong class**: open Settings on the card and press **Swap**
  (two classes) or fix the class names.
- **Slow**: switch off detectors you do not need, draw a zone and tick "analyse
  only the zone area", lower the image size of heavy detectors (Faster R-CNN:
  try 480), or run on a GPU.
- **Open the dashboard on your phone**: set `host: 0.0.0.0` in `config.yaml`, then
  browse to `http://<your-PC-IP>:8000` on the same Wi-Fi.
