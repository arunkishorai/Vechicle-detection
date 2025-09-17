import cv2
from tracker import EuclideanDistTracker

tracker = EuclideanDistTracker()

cap = cv2.VideoCapture("highway.mp4")

object_detector = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=50, detectShadows=True)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width = frame.shape[:2]
    # Define center ROI (e.g., center half of the frame)
    roi_x = width // 4
    roi_y = height // 4
    roi_w = width // 2
    roi_h = height // 2
    roi = frame[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]

    # Apply background subtraction to the center ROI
    mask = object_detector.apply(roi)
    # Morphological operations to remove noise and fill gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    _, mask = cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    detections = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 200:
            x, y, w, h = cv2.boundingRect(cnt)
            # Adjust coordinates to full frame
            detections.append([x + roi_x, y + roi_y, w, h])

    boxes_ids = tracker.update(detections)

    for box_id in boxes_ids:
        x, y, w, h, id = box_id
        cv2.putText(frame, str(id), (x, y - 15), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

    cv2.imshow("Frame", frame)

    key = cv2.waitKey(30)
    if key == 27:
        
        break

cap.release()
cv2.destroyAllWindows()
