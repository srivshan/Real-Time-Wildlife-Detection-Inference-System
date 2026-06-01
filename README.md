Real-Time Wildlife Detection & Inference System

An end-to-end wildlife computer vision pipeline using EfficientNet-B0, YOLOv8, ONNX, and TensorRT for classification, detection, and optimized inference.

Results
Classification (EfficientNet-B0)
Validation Accuracy: 72.56%

Wildlife Detection (YOLOv8)
Precision: 94.2%
Recall: 84.2%
mAP@50: 93.0%
mAP@50-95: 74.6%

Optimization
TensorRT FP16: 8.7× faster inference

Tech Stack
PyTorch, YOLOv8, OpenCV, ONNX, TensorRT

Setup
git clone <repo-url>
cd Real-Time-Wildlife-Detection-Inference-System

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
