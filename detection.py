import cv2
import numpy as np

def preprocess(img):
    inv = 1.0 / 1.25
    table = np.array([(i / 255.0) ** inv * 255 for i in range(256)]).astype("uint8")
    img = cv2.LUT(img, table)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.createCLAHE(2.0,(8,8)).apply(l)
    img = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)

    img = cv2.bilateralFilter(img, 7, 75, 75)
    return img

# COLOR CANDIDATES
def color_candidates(img):
    def extract_boxes_from_mask(mask, min_area=376, kernel_size=3):
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, 2)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for c in cnts:
            if cv2.contourArea(c) >= min_area:
                boxes.append(cv2.boundingRect(c))

        return boxes

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # cv2.imshow("hsv", hsv)

    red = cv2.bitwise_or(
        cv2.inRange(hsv,(-10,60,60),(18,250,255)),
        cv2.inRange(hsv,(170,60,60),(180,250,255))
    )
    blue   = cv2.inRange(hsv,(90,50,80),(140,255,255))
    
    white  = cv2.inRange(hsv,(0,0,180),(180,70,255))

    boxes_red    = extract_boxes_from_mask(red, kernel_size=1)
    boxes_blue   = extract_boxes_from_mask(blue)
    boxes_white  = extract_boxes_from_mask(white)

    boxes = (
        boxes_red + boxes_blue + boxes_white)

    return boxes


# MSER (guided, glare-safe)
def mser_candidates(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mser = cv2.MSER_create(delta = 9, min_area=300, max_area=1000)

    regions,_ = mser.detectRegions(gray)
    boxes=[]

    for r in regions:
        x,y,w,h = cv2.boundingRect(r)
        ar = w / float(h)
        if 0.4 < ar < 2.2:
            boxes.append((x,y,w,h))

    return boxes

# =========================================================
# SHAPE REJECTION
def shape_refine(img, boxes):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)

    mag = cv2.magnitude(sx, sy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    edges = cv2.Canny(mag, 30, 100)

    refined = []
    H, W = gray.shape

    for x, y, w, h in boxes:
        area = w * h
        if area < 400 or area > 0.15 * H * W:
            continue

        roi = edges[y:y+h, x:x+w]
        if roi.size == 0:
            continue

        edge_density = np.sum(roi > 0) / area

        if edge_density < 0.015:
            continue

        refined.append((x, y, w, h))

    return refined

# NMS

def nms(boxes,th=0.4):
    if not boxes:
        return []
    boxes=np.array(boxes)
    x,y,w,h=boxes.T
    x2,y2=x+w,y+h
    area=w*h
    order=area.argsort()[::-1]
    keep=[]

    while order.size:
        i=order[0]
        keep.append(tuple(boxes[i]))
        xx1=np.maximum(x[i],x[order[1:]])
        yy1=np.maximum(y[i],y[order[1:]])
        xx2=np.minimum(x2[i],x2[order[1:]])
        yy2=np.minimum(y2[i],y2[order[1:]])
        inter=np.maximum(0,xx2-xx1)*np.maximum(0,yy2-yy1)
        iou=inter/(area[i]+area[order[1:]]-inter+1e-5)
        order=order[1:][iou<th]
    return keep


def detect_signs(img):
    img_p = preprocess(img)

    boxes=[]
    boxes += color_candidates(img_p)
    #boxes += mser_candidates(img_p)
    boxes = shape_refine(img_p, boxes)

    boxes = nms(boxes)

    return boxes

def get_rois(img):
    return detect_signs(img)

# =========================================================
# DEMO
# =========================================================

if __name__ == "__main__":
    img = cv2.imread("img/rs100.jpg")
    boxes = detect_signs(img)

    for x,y,w,h in boxes:
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)

    cv2.imshow("Road Sign Candidates", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

