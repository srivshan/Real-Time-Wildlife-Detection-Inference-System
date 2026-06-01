from ultralytics import YOLO

model = YOLO(
    "detection/best.pt"
)

model.export(
    format="onnx",
    dynamic=False,
    simplify=True,
    imgsz=640
)