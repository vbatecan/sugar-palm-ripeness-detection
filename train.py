from ultralytics import YOLO
from torchvision.ops import nms
import torch
from ultralytics.utils.torch_utils import EarlyStopping

# Load a model
model = YOLO("yolo11s.pt")

callbacks = [
    EarlyStopping(patience=30)
]

# Train the model
results = model.train(
    data="Fruit-Ripe-Detection-6/data.yaml",
    epochs=200,
    imgsz=640,
    batch=-1,
    save=True,
    device=0,
    patience=50,
    warmup_epochs=9.0,  # Gradually increase LR over first 3 epochs
    # optimizer="AdamW",
    optimizer="AdamW",
    lr0=0.01,
    lrf=0.1,
    cos_lr=True,
    plots=True,
    dropout=0.5,
    weight_decay=0.0005,
)

# Save the model
model.export(format="onnx")

# Evaluate the model
metrics = model.val()
