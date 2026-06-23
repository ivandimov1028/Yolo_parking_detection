import cv2
import numpy as np
import json
import os
from ultralytics import YOLO

# ==========================================
# CONFIG
# ==========================================

VIDEO_PATH = "parking_lot.mp4"
JSON_FILE = "parking_spaces.json"
MODEL_PATH = "yolov8m.pt"

# UI toggles
SHOW_BOXES = True
SHOW_DOTS = True

# Detection confidence threshold (used for predict and later filtering)
CONF_THRESHOLD = 0.25

# ==========================================
# LOAD YOLO MODEL
# ==========================================

model = YOLO(MODEL_PATH)
print(f"Loaded model: {MODEL_PATH}")
print("Model names:", getattr(model, 'names', None))

# ==========================================
# LOAD SAVED POLYGONS
# ==========================================

parking_spaces = []

if os.path.exists(JSON_FILE):
    with open(JSON_FILE, "r") as f:
        parking_spaces = json.load(f)

current_polygon = []

# ==========================================
# MOUSE CALLBACK
# ==========================================

def mouse_callback(event, x, y, flags, param):
    global current_polygon

    if event == cv2.EVENT_LBUTTONDOWN:
        current_polygon.append([x, y])
        print(f"Added point: ({x}, {y})")

# ==========================================
# SAVE POLYGONS
# ==========================================

def save_polygons():
    with open(JSON_FILE, "w") as f:
        json.dump(parking_spaces, f, indent=4)

    print(f"Saved {len(parking_spaces)} parking spaces")

# ==========================================
# RESIZE FRAME FUNCTION
# ==========================================

SCALE = 0.50

def resize_frame(frame, scale=SCALE):
    height, width = frame.shape[:2]
    new_width = int(width * scale)
    new_height = int(height * scale)
    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    return resized

# ==========================================
# VIDEO SOURCE
# ==========================================

cap = cv2.VideoCapture("parking_lot_2.mp4")

cv2.namedWindow("Parking Monitor")
cv2.setMouseCallback("Parking Monitor", mouse_callback)

# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # Resize frame to 50% scale
    frame = resize_frame(frame)

    display = frame.copy()

    # ======================================
    # YOLO DETECTION (explicit predict with class filter)
    # ======================================

    # Request predictions (no class filter for debugging). Use single CONF_THRESHOLD.
    results = model.predict(
        frame,
        conf=CONF_THRESHOLD,
        verbose=False
    )

    # Debug: print how many raw detections and their details
    raw_count = len(results[0].boxes)

    # Fallback: try calling the model directly if predict returned no boxes
    results_to_use = results
    if raw_count == 0:
        alt_results = model(frame, verbose=False)
        alt_count = len(alt_results[0].boxes)

        if alt_count > 0:
            results_to_use = alt_results

    vehicle_points = []

    for result in results_to_use:

        for box in result.boxes:

            # Confidence filter
            confidence = float(box.conf[0])

            if confidence < CONF_THRESHOLD:
                continue

            cls = int(box.cls[0])

            # COCO:
            # 2 = car
            # 5 = bus
            # 7 = truck
            if cls not in [2, 5, 7]:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Bottom-center point of vehicle
            cx = (x1 + x2) // 2
            cy = y2

            vehicle_points.append((cx, cy))

            # Vehicle bounding box (toggleable)
            if SHOW_BOXES:
                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 255),
                    2
                )

                # Confidence score
                cv2.putText(
                    display,
                    f"{confidence:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    2
                )

            # Ground contact point (toggleable)
            if SHOW_DOTS:
                cv2.circle(
                    display,
                    (cx, cy),
                    5,
                    (255, 0, 255),
                    -1
                )

    # ======================================
    # OCCUPANCY DETECTION
    # ======================================

    occupied_count = 0

    for index, polygon in enumerate(parking_spaces):

        pts = np.array(polygon, dtype=np.int32)
        # ensure contour has shape (N,1,2) which OpenCV expects for pointPolygonTest
        if pts.ndim == 2:
            contour = pts.reshape((-1, 1, 2))
        else:
            contour = pts

        occupied = False
        assigned_vehicle_idx = None

        for v_idx, point in enumerate(vehicle_points):

            # pointPolygonTest expects a float tuple and a contour in (N,1,2) shape
            inside = cv2.pointPolygonTest(
                contour,
                (float(point[0]), float(point[1])),
                False
            )

            # Treat points on the edge (0) as occupied as well
            if inside >= 0:
                occupied = True
                assigned_vehicle_idx = v_idx
                break

        if occupied:

            occupied_count += 1

            color = (0, 0, 255)  # Red

            # If we matched a vehicle point, draw a red marker on that vehicle
            if assigned_vehicle_idx is not None and SHOW_DOTS:
                vp = vehicle_points[assigned_vehicle_idx]
                cv2.circle(display, (int(vp[0]), int(vp[1])), 6, (0, 0, 255), -1)
                cv2.putText(
                    display,
                    f"P{index + 1}",
                    (int(vp[0]) + 8, int(vp[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2
                )
        else:

            color = (0, 255, 0)  # Green

        cv2.polylines(
            display,
            [pts],
            True,
            color,
            2
        )

        # Parking space ID
        M = cv2.moments(pts)

        if M["m00"] != 0:

            center_x = int(M["m10"] / M["m00"])
            center_y = int(M["m01"] / M["m00"])

            cv2.putText(
                display,
                f"P{index + 1}",
                (center_x - 10, center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

    # ======================================
    # CURRENT POLYGON BEING DRAWN
    # ======================================

    if len(current_polygon) > 0:

        pts = np.array(current_polygon, dtype=np.int32)

        for point in current_polygon:

            cv2.circle(
                display,
                tuple(point),
                5,
                (255, 0, 0),
                -1
            )

        if len(current_polygon) > 1:

            cv2.polylines(
                display,
                [pts],
                False,
                (255, 0, 0),
                2
            )

    # ======================================
    # STATISTICS
    # ======================================

    total_spaces = len(parking_spaces)
    free_spaces = total_spaces - occupied_count

    occupancy_percentage = 0

    if total_spaces > 0:
        occupancy_percentage = (
            occupied_count / total_spaces
        ) * 100

    # Background panel
    cv2.rectangle(
        display,
        (10, 10),
        (320, 170),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        display,
        f"Occupied: {occupied_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        display,
        f"Free: {free_spaces}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        f"Total: {total_spaces}",
        (20, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display,
        f"Full: {occupancy_percentage:.1f}%",
        (20, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # Show toggle states
    box_state = "ON" if SHOW_BOXES else "OFF"
    dot_state = "ON" if SHOW_DOTS else "OFF"
    
    box_color = (0, 255, 0) if SHOW_BOXES else (0, 0, 255)  # Green if ON, Red if OFF
    dot_color = (0, 255, 0) if SHOW_DOTS else (0, 0, 255)   # Green if ON, Red if OFF

    cv2.putText(
        display,
        f"Boxes: {box_state}",
        (350, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.3,
        box_color,
        1
    )

    cv2.putText(
        display,
        f"Dots: {dot_state}",
        (350, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.3,
        dot_color,
        1
    )

    # ======================================
    # DISPLAY
    # ======================================

    cv2.imshow("Parking Monitor", display)

    key = cv2.waitKey(20) & 0xFF

    # K = finish polygon
    if key == ord('k'):

        if len(current_polygon) >= 3:

            parking_spaces.append(
                current_polygon.copy()
            )

            print(
                f"Parking space added. Total spaces: {len(parking_spaces)}"
            )

            current_polygon.clear()

    # S = save polygons
    elif key == ord('s'):

        save_polygons()

    # C = clear current polygon
    elif key == ord('c'):

        current_polygon.clear()

        print("Current polygon cleared")

    # U = undo last saved space
    elif key == ord('u'):

        if parking_spaces:

            parking_spaces.pop()

            print(
                f"Removed last parking space. Remaining: {len(parking_spaces)}"
            )

    # Toggle boxes
    elif key == ord('b'):

        SHOW_BOXES = not SHOW_BOXES
        print(f"SHOW_BOXES set to {SHOW_BOXES}")

    # Toggle dots
    elif key == ord('d'):

        SHOW_DOTS = not SHOW_DOTS
        print(f"SHOW_DOTS set to {SHOW_DOTS}")

    # ESC = save and exit
    elif key == 27:

        save_polygons()

        break

cap.release()
cv2.destroyAllWindows()