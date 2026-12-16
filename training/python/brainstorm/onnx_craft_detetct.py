import onnxruntime as rt
import numpy as np
import cv2

MODEL_PATH = r"C:\Users\dmi83\Downloads\craftmlt25k.onnx"

IMAGE_PATH =r"C:\Users\dmi83\Downloads\container\original.jpg"

THRESHOLD_DETECTION = 0.2 # 0.7
THRESHOLD_TEXT = 0.02 # 0.4
THRESHOLD_LINK = 0.02 # 0.4
THRESHOLD_SIZE = 10 # 10

def preprocess(image):
    # should be RGB order
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype("float32")
    mean = np.array([0.485, 0.456, 0.406])
    variance = np.array([0.229, 0.224, 0.225])

    image -= mean * 255
    image /= variance * 255
    return image

def resize(image, target_size=640):
    height, width = image.shape[:2]
    ratiox = float(target_size) / float(width)
    ratioy = float(target_size) / float(height)
    ratio = min(ratiox, ratioy)
    new_width = int(ratio * width)
    new_height = int(ratio * height)

    new_width += new_width % 16
    new_height += new_height % 16

    return cv2.resize(image, (new_width, new_height))

def getBoxes(
    y_pred,
    detection_threshold=THRESHOLD_DETECTION,
    text_threshold=THRESHOLD_TEXT,
    link_threshold=THRESHOLD_LINK,
    size_threshold=THRESHOLD_SIZE,
):
    box_groups = []
    for y_pred_cur in y_pred:
        # Prepare data
        textmap = y_pred_cur[..., 0].copy()
        linkmap = y_pred_cur[..., 1].copy()
        img_h, img_w = textmap.shape

        _, text_score = cv2.threshold(
            textmap, thresh=text_threshold, maxval=1, type=cv2.THRESH_BINARY
        )
        _, link_score = cv2.threshold(
            linkmap, thresh=link_threshold, maxval=1, type=cv2.THRESH_BINARY
        )
        n_components, labels, stats, _ = cv2.connectedComponentsWithStats(
            np.clip(text_score + link_score, 0, 1).astype("uint8"), connectivity=4
        )
        boxes = []
        for component_id in range(1, n_components):
            # Filter by size
            size = stats[component_id, cv2.CC_STAT_AREA]

            if size < size_threshold:
                continue

            # If the maximum value within this connected component is less than
            # text threshold, we skip it.
            if np.max(textmap[labels == component_id]) < detection_threshold:
                continue

            # Make segmentation map. It is 255 where we find text, 0 otherwise.
            segmap = np.zeros_like(textmap)
            segmap[labels == component_id] = 255
            segmap[np.logical_and(link_score, text_score)] = 0
            x, y, w, h = [
                stats[component_id, key]
                for key in [
                    cv2.CC_STAT_LEFT,
                    cv2.CC_STAT_TOP,
                    cv2.CC_STAT_WIDTH,
                    cv2.CC_STAT_HEIGHT,
                ]
            ]

            # Expand the elements of the segmentation map
            niter = int(np.sqrt(size * min(w, h) / (w * h)) * 2)
            sx, sy = max(x - niter, 0), max(y - niter, 0)
            ex, ey = min(x + w + niter + 1, img_w), min(y + h + niter + 1, img_h)
            segmap[sy:ey, sx:ex] = cv2.dilate(
                segmap[sy:ey, sx:ex],
                cv2.getStructuringElement(cv2.MORPH_RECT, (1 + niter, 1 + niter)),
            )

            # Make rotated box from contour
            contours = cv2.findContours(
                segmap.astype("uint8"),
                mode=cv2.RETR_TREE,
                method=cv2.CHAIN_APPROX_SIMPLE,
            )[-2]
            contour = contours[0]
            box = cv2.boxPoints(cv2.minAreaRect(contour))

            # Check to see if we have a diamond
            w, h = np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[1] - box[2])
            box_ratio = max(w, h) / (min(w, h) + 1e-5)
            if abs(1 - box_ratio) <= 0.1:
                l, r = contour[:, 0, 0].min(), contour[:, 0, 0].max()
                t, b = contour[:, 0, 1].min(), contour[:, 0, 1].max()
                box = np.array([[l, t], [r, t], [r, b], [l, b]], dtype=np.float32)
            else:
                # Make clock-wise order
                box = np.array(np.roll(box, 4 - box.sum(axis=1).argmin(), 0))
            boxes.append(2 * box)
        box_groups.append(np.array(boxes))
    return box_groups

def threshold(heat, thresh=0.4):
    return cv2.threshold(
            heat, thresh=thresh, maxval=1, type=cv2.THRESH_BINARY
        )[1]
    
def blend(heat, image):
    return cv2.addWeighted(cv2.resize(image, (heat.shape[1],heat.shape[0])), 0.5, cv2.cvtColor((heat*255).astype('uint8'), cv2.COLOR_GRAY2BGR), 0.5, 0.0)

if __name__ == "__main__":
    model = rt.InferenceSession(MODEL_PATH, providers=rt.get_available_providers())

    # Read image
    image: np.ndarray = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)
    image = resize(image, 640)

    # Prediction
    y_pred, features = model.run(None, {model.get_inputs()[0].name: preprocess(image).transpose((2,0,1))[np.newaxis,...]})

    boxes = getBoxes(y_pred)
    
    # Draw boxes
    color=(255, 0, 0)
    thickness=2
    for box in boxes:
        cv2.polylines(img=image, pts=box.astype('int32'), color=color, thickness=thickness, isClosed=True)
    cv2.imshow('Image', image)
    
    # Some experiment
    textmap = np.squeeze(y_pred[..., 0].copy())
    linkmap = np.squeeze(y_pred[..., 1].copy())
    
    cv2.imshow('textmap', textmap)
    cv2.imshow('linkmap', linkmap)
    cv2.imshow('textmap-threshold', threshold(textmap, 0.4))
    cv2.imshow('sum', np.clip(textmap + linkmap, 0, 1))
    cv2.imshow('blend', blend(textmap, image))
    
    '''
    source_craft = (cv2.imread("C:/Projects/GitHub/ultimate/KYC_OCR/samples/graph_match/source.png", cv2.IMREAD_GRAYSCALE)/255.0).astype('float32')    
    cv2.imshow('blend_source', blend(threshold(source_craft), image))
    cv2.imshow('blend_textmap', blend(threshold(textmap), image))'''
    
    cv2.waitKey(0)