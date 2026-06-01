from ultralytics import YOLO

model = YOLO(
    "yolov8n.pt"
)

results = model.train(
    data="wildlife.yaml",

    epochs=30,

    imgsz=640,

    batch=16,

    device=0,

    workers=4,

    pretrained=True,

    patience=5,

    project="wildlife_yolo",

    name="exp1"
)