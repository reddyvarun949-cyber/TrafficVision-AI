"""TrafficVision-AI: raw traffic video in -> annotated video out (vehicle type + Indian number plate).

    python app.py                    # every new video in input_videos/
    python app.py clip.mp4           # one video (or a folder of videos)
    python app.py --force            # redo videos that already have results

Each video gives  outputs/<name>/annotated.mp4  and  outputs/<name>/vehicles.csv
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
if os.path.exists(VENV_PY) and os.path.normcase(sys.executable) != os.path.normcase(VENV_PY):
    child = subprocess.Popen([VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])  # rerun inside .venv
    while True:
        try:
            sys.exit(child.wait())
        except KeyboardInterrupt:  # Ctrl+C reaches the child too; let it finish cleanly
            pass

import argparse
import csv
import re
from collections import Counter, defaultdict

import cv2
import easyocr
import imageio_ffmpeg
from ultralytics import YOLO

VEHICLES = {1: "Bicycle", 2: "Car", 3: "Two-wheeler", 5: "Bus", 7: "Truck"}  # COCO class -> label
COLOURS = {"Car": (0, 200, 0), "Two-wheeler": (255, 160, 0), "Bus": (0, 140, 255),
           "Truck": (0, 0, 230), "Bicycle": (200, 0, 200)}
TRACKER = os.path.join(ROOT, "models", "tracker.yaml")
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv"}

STATES = set("AN AP AR AS BR CG CH DD DL GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD PB PY "
             "RJ SK TN TR TS UK UP WB".split())
TO_LETTER = dict(zip("01245678", "OIZASGTB"))
TO_DIGIT = dict(zip("ODQUILTZSGBA", "000011725684"))
STATE_FIX = dict(zip("HNMVUIJF", "WWWWWTTT"))  # common OCR slips on the first letter (HB -> WB)
MIN_PLATE_W = 50                                 # px; narrower plates are unreadable
PATTERNS = {10: "LLDDLLDDDD", 9: "LLDDLDDDD"}   # TS09EA1234, WB23E0998


def normalize_plate(raw):
    """Raw OCR text -> valid Indian plate (fixing O/0, B/8, HB->WB ...), or None."""
    s = re.sub(r"[^A-Z0-9]", "", raw.upper())
    pat = PATTERNS.get(len(s))
    if not pat:
        return None
    s = "".join(TO_LETTER.get(c, c) if p == "L" else TO_DIGIT.get(c, c) for c, p in zip(s, pat))
    if s[:2] not in STATES:
        s = STATE_FIX.get(s[0], s[0]) + s[1:]
    return s if s[:2] in STATES and re.fullmatch(r"[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}", s) else None


class PlateReader:
    def __init__(self):
        self.detector = YOLO(os.path.join(ROOT, "models", "plate_detector.pt"))
        self.ocr = easyocr.Reader(["en"], gpu=False, verbose=False)

    def detect(self, frame):
        r = self.detector(frame, verbose=False, conf=0.25, imgsz=1280)[0]
        boxes = [(*map(int, b), c) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        return [b for b in boxes if b[2] - b[0] >= MIN_PLATE_W]  # smaller plates can't be read

    def read(self, frame, box):
        x1, y1, x2, y2, _ = box
        pad = max(2, (y2 - y1) // 6)
        crop = frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        if crop.shape[0] < 8 or crop.shape[1] < 8:
            return None
        k = 96 / crop.shape[0]
        big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        res = self.ocr.readtext(big, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        res.sort(key=lambda r: (r[0][0][1] // (big.shape[0] * 0.35), r[0][0][0]))  # rows, left->right
        return normalize_plate("".join(r[1] for r in res))


def plate_of(vbox, plates):
    """The plate box on this vehicle's lower part, if any."""
    x1, y1, x2, y2 = vbox
    h = y2 - y1
    inside = [p for p in plates if x1 <= (p[0] + p[2]) / 2 <= x2
              and y1 + 0.3 * h <= (p[1] + p[3]) / 2 <= y2 + 0.12 * h]
    return min(inside, key=lambda p: abs(p[3] - y2) / max(0.05, p[4])) if inside else None


def draw(img, box, label, colour):
    fs = max(1.0, min(img.shape[:2]) / 720)
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), colour, max(2, int(2 * fs)))
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * fs, 2)
    ty = y1 - 8 if y1 > th + 12 else y1 + th + 8
    lx = max(0, min(x1, img.shape[1] - tw - 8))  # keep the label inside the frame
    text = (0, 0, 0) if sum(colour) > 380 else (255, 255, 255)  # dark text on bright colours
    cv2.rectangle(img, (lx, ty - th - 6), (lx + tw + 8, ty + 6), colour, -1)
    cv2.putText(img, label, (lx + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * fs, text, 2, cv2.LINE_AA)


def process(path, out_dir, plates, plate_every):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"  cannot open {path}, skipped")
        return
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, total = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "annotated.partial.mp4")
    writer = imageio_ffmpeg.write_frames(tmp, (W, H), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                         quality=7, macro_block_size=2, output_params=["-movflags", "+faststart"])
    writer.send(None)
    model = YOLO(os.path.join(ROOT, "models", "vehicle_detector.pt"))  # fresh tracker per video
    types, plate_votes, seen = defaultdict(Counter), defaultdict(Counter), Counter()
    n, finished = 0, False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                finished = True
                break
            r = model.track(frame, persist=True, verbose=False, conf=0.1, imgsz=640, tracker=TRACKER,
                            classes=list(VEHICLES), agnostic_nms=True)[0]
            tracks = []
            if r.boxes.id is not None:
                for b, c, i in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.id.tolist()):
                    i = int(i)
                    types[i][VEHICLES[int(c)]] += 1
                    seen[i] += 1
                    tracks.append((i, tuple(map(int, b))))
            # plates are slow: look every Nth frame, until a vehicle has 5 agreeing reads
            need = [t for t in tracks if sum(plate_votes[t[0]].values()) < 5]
            if need and n % plate_every == 0:
                boxes, budget = plates.detect(frame), 3
                for i, b in sorted(need, key=lambda t: sum(plate_votes[t[0]].values())):
                    pb = plate_of(b, boxes)
                    if pb and budget:
                        budget -= 1
                        if p := plates.read(frame, pb):
                            if not plate_votes[i]:
                                print(f"  vehicle #{i}: plate {p}")
                            plate_votes[i][p] += 1
            for i, b in tracks:
                vtype = types[i].most_common(1)[0][0]
                plate = plate_votes[i].most_common(1)[0][0] if plate_votes[i] else ""
                draw(frame, b, f"#{i} {vtype}" + (f" | {plate}" if plate else ""), COLOURS[vtype])
            writer.send(frame)
            n += 1
            if n % 50 == 0:
                print(f"  {n}/{total} frames")
    except KeyboardInterrupt:
        print("  stopped by Ctrl+C")
    finally:
        cap.release()
        writer.close()

    with open(os.path.join(out_dir, "vehicles.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["vehicle_id", "type", "plate", "frames_seen"])
        for i in sorted(seen):
            if seen[i] >= 5:  # ignore flickering false detections
                plate = plate_votes[i].most_common(1)[0][0] if plate_votes[i] else "not readable"
                w.writerow([i, types[i].most_common(1)[0][0], plate, seen[i]])
    if finished:
        os.replace(tmp, os.path.join(out_dir, "annotated.mp4"))
        print(f"  done: {out_dir}\\annotated.mp4")
    else:
        print(f"  partial result: {tmp} (run again to redo this video)")


def main():
    ap = argparse.ArgumentParser(description="Raw traffic video -> annotated video (vehicle type + plate)")
    ap.add_argument("input", nargs="?", default=os.path.join(ROOT, "input_videos"), help="video file or folder")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"), help="output folder")
    ap.add_argument("--plate-every", type=int, default=10, help="look for plates every Nth frame (1 = all)")
    ap.add_argument("--force", action="store_true", help="redo videos that already have results")
    args = ap.parse_args()

    src = os.path.abspath(args.input)
    if os.path.isdir(src):
        videos = sorted(os.path.join(src, f) for f in os.listdir(src) if os.path.splitext(f)[1].lower() in VIDEO_EXT)
    elif os.path.isfile(src):
        videos = [src]
    else:
        sys.exit(f"Not found: {src}")
    todo = []
    for v in videos:
        out_dir = os.path.join(args.out, os.path.splitext(os.path.basename(v))[0])
        done = os.path.join(out_dir, "annotated.mp4")
        if not args.force and os.path.exists(done) and os.path.getmtime(done) >= os.path.getmtime(v):
            print(f"skip {os.path.basename(v)} (already done, --force to redo)")
        else:
            todo.append((v, out_dir))
    if not todo:
        sys.exit("Nothing to do. Put videos in input_videos/ (or pass a path).")

    print("Loading models...")
    plates = PlateReader()
    for v, out_dir in todo:
        print(f"\n=== {os.path.basename(v)}")
        process(v, out_dir, plates, max(1, args.plate_every))


if __name__ == "__main__":
    main()
