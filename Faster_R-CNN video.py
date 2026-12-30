
import torch
import torchvision
import cv2
import os
import json

from PIL import Image
from torchvision.transforms import functional as TF

from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn
)

from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# IMPORTANT: Change this to the exact filename of your
# successfully completed full-training model.
MODEL_PATH = "faster_rcnn_aircraft_smoketest.pth"

VIDEO_PATH = "Su-34 Assault Fighter Bomber.mp4"

OUTPUT_PATH = "faster_rcnn_video_result.mp4"

CLASS_MAPPING_PATH = "aircraft_dataset_new/class_mapping.json"

NUM_CLASSES = 115

IMAGE_SIZE = 512

CONF_THRESHOLD = 0.5

# Process every frame.
FRAME_SKIP = 1

print("==========================================")
print("FASTER R-CNN AIRCRAFT VIDEO DETECTION")
print("==========================================")

print("Device:", DEVICE)


# ============================================================
# 2. LOAD CLASS MAPPING
# ============================================================

if not os.path.isfile(CLASS_MAPPING_PATH):
    raise FileNotFoundError(
        f"Class mapping not found: {CLASS_MAPPING_PATH}"
    )

with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as file:
    class_mapping = json.load(file)

if len(class_mapping) + 1 != NUM_CLASSES:
    raise ValueError(
        "Class mapping does not match NUM_CLASSES."
    )

# Faster R-CNN reserves class 0 for background.
id_to_class = {
    class_id + 1: class_name
    for class_name, class_id in class_mapping.items()
}

print("Aircraft categories:", len(class_mapping))


# ============================================================
# 3. LOAD MODEL ARCHITECTURE
# ============================================================

def get_model(num_classes):

    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=None
    )

    # Match the training configuration.
    model.transform.min_size = (IMAGE_SIZE,)
    model.transform.max_size = IMAGE_SIZE

    in_features = (
        model.roi_heads.box_predictor.cls_score.in_features
    )

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes
    )

    # Match the inference configuration.
    model.rpn.pre_nms_top_n_test = 500
    model.rpn.post_nms_top_n_test = 300

    return model


# ============================================================
# 4. LOAD TRAINED WEIGHTS
# ============================================================

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

print("\nLoading trained Faster R-CNN model...")

model = get_model(NUM_CLASSES)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint,
    strict=True
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")


# ============================================================
# 5. OPEN VIDEO
# ============================================================

if not os.path.isfile(VIDEO_PATH):
    raise FileNotFoundError(
        f"Input video not found: {VIDEO_PATH}"
    )

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError(
        "Unable to open input video."
    )

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    raise RuntimeError(
        "Invalid video frame rate."
    )

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

print("\nVideo information:")
print("Resolution:", width, "x", height)
print("FPS:", fps)
print("Total frames:", total_frames)


# ============================================================
# 6. CREATE OUTPUT VIDEO
# ============================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_PATH,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    cap.release()

    raise RuntimeError(
        "Unable to create output video."
    )


# ============================================================
# 7. VIDEO INFERENCE
# ============================================================

print("\nStarting aircraft detection...\n")

frame_count = 0
processed_frames = 0
total_detections = 0

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        # ----------------------------------------------------
        # Optional frame skipping
        # ----------------------------------------------------

        if (frame_count - 1) % FRAME_SKIP != 0:

            out.write(frame)
            continue

        # ----------------------------------------------------
        # Convert BGR to RGB
        # ----------------------------------------------------

        img_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(img_rgb)

        # Convert image into tensor.
        img_tensor = TF.to_tensor(image).to(DEVICE)

        # ----------------------------------------------------
        # Run inference
        # ----------------------------------------------------

        with torch.inference_mode():

            prediction = model([img_tensor])

        boxes = prediction[0]["boxes"]
        scores = prediction[0]["scores"]
        labels = prediction[0]["labels"]

        frame_detections = 0

        # ----------------------------------------------------
        # Draw bounding boxes
        # ----------------------------------------------------

        for box, score, label in zip(
            boxes,
            scores,
            labels
        ):

            confidence = score.item()

            if confidence < CONF_THRESHOLD:
                continue

            x1, y1, x2, y2 = box.tolist()

            # Keep coordinates within the frame.
            x1 = max(0, min(int(x1), width - 1))
            y1 = max(0, min(int(y1), height - 1))
            x2 = max(0, min(int(x2), width - 1))
            y2 = max(0, min(int(y2), height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            class_name = id_to_class.get(
                label.item(),
                "Unknown"
            )

            # Draw bounding box.
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw aircraft name and confidence.
            text = (
                f"{class_name} | {confidence:.2f}"
            )

            text_y = max(20, y1 - 10)

            cv2.putText(
                frame,
                text,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            frame_detections += 1

        total_detections += frame_detections
        processed_frames += 1

        # ----------------------------------------------------
        # Display frame information
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"Aircraft detections: {frame_detections}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        # Save processed frame.
        out.write(frame)

        if frame_count % 50 == 0:

            print(
                f"Processed {frame_count}/{total_frames} "
                f"frames | Current detections: "
                f"{frame_detections}"
            )


finally:

    # ========================================================
    # 8. RELEASE RESOURCES
    # ========================================================

    cap.release()
    out.release()


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n==========================================")
print("VIDEO DETECTION COMPLETED")
print("==========================================")

print("Total frames:", total_frames)
print("Frames processed:", processed_frames)

print("Total aircraft predictions:", total_detections)

print("Confidence threshold:", CONF_THRESHOLD)

print("Output video:", OUTPUT_PATH)

print("==========================================")
