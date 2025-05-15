from multiprocessing.spawn import freeze_support

from ultralytics import YOLO
from ultralytics.utils.torch_utils import EarlyStopping

def train():
    # Load a model
    model = YOLO("yolo11s.pt")

    callbacks = [
        EarlyStopping(patience=30)
    ]

    # Train the model
    results = model.train(
        data="Fruit-Ripe-Detection-7/data.yaml",
        epochs=200,
        imgsz=800,
        batch=-1,
        save=True,
        device=0,
        patience=75,
        warmup_epochs=5.0,  # Gradually increase LR over first 3 epochs
        # optimizer="AdamW",
        optimizer="auto",
        # lr0=0.05,
        # lrf=0.1,
        cos_lr=True,
        plots=True,
        dropout=0.5,
        weight_decay=0.001,
    )

    # Save the model
    model.export(format="onnx")

    # Evaluate the model
    metrics = model.val()

    # Print the metrics
    print(metrics.box.map)
    print(metrics.box.map50)


if __name__ == '__main__':
    freeze_support()
    train()