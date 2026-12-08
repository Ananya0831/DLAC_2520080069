
import torch
import cv2
import ultralytics
from ultralytics import YOLOWorld
from pathlib import Path

print("========== ENVIRONMENT CHECK ==========")

print("PyTorch:", torch.__version__)
print("Ultralytics:", ultralytics.__version__)
print("OpenCV:", cv2.__version__)

print("\n========== GPU CHECK ==========")

if torch.cuda.is_available():
    print("GPU Available: Yes")
    print("GPU Name:", torch.cuda.get_device_name(0))
    print("CUDA Version:", torch.version.cuda)
else:
    print("GPU Available: No")
    print("Running on CPU")

print("\n========== MODEL CHECK ==========")

model_path = Path("models/yolov8s-worldv2.pt")

if not model_path.exists():
    raise FileNotFoundError(
        f"Model not found: {model_path.resolve()}"
    )

model = YOLOWorld(str(model_path))

print("Model loaded successfully!")
print("Model type:", type(model).__name__)

print("\n========== SETUP COMPLETE ==========")
