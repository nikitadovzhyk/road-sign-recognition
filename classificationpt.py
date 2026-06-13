import cv2
import torch
import torch.nn as nn
import numpy as np

IMG_SIZE = 128


# ===== MODEL DEFINITION (must match training!) =====
class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class RoadSignClassifierPT:
    def __init__(self, model_path, class_names, device="cpu"):
        self.device = torch.device(device)
        self.class_names = class_names

        self.model = TrafficSignCNN(len(class_names))
        checkpoint = torch.load(model_path, map_location=self.device)

        if "model_state" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state"])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.to(self.device)
        self.model.eval()

    def predict(self, img, boxes, conf_thresh=0.7):
        detections = []

        for (x, y, w, h) in boxes:
            roi = img[y:y+h, x:x+w]
            if roi.size == 0:
                continue

            roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            roi = roi[:, :, ::-1]          # BGR → RGB
            roi = roi.astype("float32") / 255.0

            roi = torch.from_numpy(roi).permute(2, 0, 1).unsqueeze(0)
            roi = roi.to(self.device)

            with torch.no_grad():
                logits = self.model(roi)
                probs = torch.softmax(logits, dim=1)[0]

            conf, cls_id = torch.max(probs, dim=0)
            conf = float(conf.item())
            cls_id = int(cls_id.item())

            if conf < conf_thresh:
                continue

            label = self.class_names[cls_id]
            if label == "BGRND":
                continue

            detections.append(((x, y, w, h), label, conf))

        return detections
