# models/

| File | What it is | Source / licence |
|---|---|---|
| `vehicle_detector.pt` | YOLOv8n trained on COCO. Vehicle classes used: car, motorcycle, bicycle, bus, truck. | Ultralytics release assets, AGPL-3.0 |
| `plate_detector.pt` | YOLOv11n fine-tuned for licence-plate detection (`license-plate-finetune-v1n.pt`) | [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection), AGPL-3.0 |

Before `plate_detector.pt` was first loaded, its pickle was checked by listing every global it imports, without loading it. It only references `torch`, `ultralytics.nn.*`, `collections.OrderedDict` and `set`.

To use a model fine-tuned on Indian classes such as auto-rickshaws, replace `vehicle_detector.pt` (and update `VEHICLES` in `app.py`). `tracker.yaml` holds the ByteTrack settings.
