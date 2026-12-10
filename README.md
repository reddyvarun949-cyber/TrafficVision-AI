# TrafficVision-AI

Raw traffic video in, annotated video out. Every vehicle gets a box with its ID, **type**
(Car, Two-wheeler, Bus, Truck, Bicycle) and **Indian number plate** when it can be read.

```
input_videos/junction.mp4  ──►  outputs/junction/annotated.mp4   (boxes + type + plate)
                                outputs/junction/vehicles.csv    (id, type, plate, frames seen)
```

## Run

```powershell
python app.py                     # every new video in input_videos/
python app.py D:\clips\cam1.mp4   # one video, or a folder of videos
python app.py --force             # redo videos that already have results
python app.py --plate-every 5     # look for plates more often (slower)
python app.py --out D:\results    # write somewhere other than outputs/
```

Or double-click `run.bat`, or press **F5** in VS Code. `app.py` restarts itself with the
project's `.venv` Python if you launch it with a different one.

Videos with an up-to-date `annotated.mp4` are skipped. Ctrl+C stops early and keeps
`annotated.partial.mp4`; that video is redone on the next run.

**Fresh machine:** `python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt`

## How it works (`app.py`, one file)

1. **Vehicles:** YOLOv8n (`models/vehicle_detector.pt`) + ByteTrack (`models/tracker.yaml`) on every
   frame, so each vehicle keeps one ID. The type is a majority vote over the frames.
2. **Plates:** every 10th frame, YOLOv11n (`models/plate_detector.pt`) finds plates, EasyOCR reads them,
   and the text is corrected to the Indian format (`HB 23 E 0998` → `WB23E0998`). The plate is a majority
   vote over up to 5 reads.
3. **Output:** H.264 MP4 at the source frame rate and resolution (plays in browsers and VS Code).

Plates narrower than about 50 px can't be read and are skipped. COCO has no auto-rickshaw class, so
autos show as Truck, Bus or Car. On a laptop CPU, expect around 1 s per 1080p frame.
