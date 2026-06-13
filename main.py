import cv2
from detection import detect_signs
from classificationpt import RoadSignClassifierPT

with open("Project/class_names.txt") as f:
    class_names = [line.strip() for line in f]

classifier = RoadSignClassifierPT(model_path="Project/model.pt", class_names=class_names, device="cpu")

img = cv2.imread("img/rs100.jpg")

boxes = detect_signs(img)
detections = classifier.predict(img, boxes, conf_thresh=0.55)

for (x, y, w, h), label, conf in detections:
    cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,0), 2)
    cv2.putText(
        img, f"{label} {conf:.2f}",
        (x, y-5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5, (0,255,0), 2
    )

cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()