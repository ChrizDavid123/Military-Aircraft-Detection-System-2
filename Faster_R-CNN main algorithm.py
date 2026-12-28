import torch
import os
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import json
# -------------------------------------------------
# 1. CONFIGURATION
# -------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "faster_rcnn_aircraft_smoketest.pth"
IMAGE_DIR = r"aircraft_dataset_new\val\images"
OUTPUT_DIR = "faster_rcnn_results"

NUM_CLASSES = 115

# Set to 0.0 initially to inspect all returned detections.
# Increase to 0.1 or 0.5 after evaluating performance.
CONF_THRESHOLD = 0.0

MAX_IMAGES = 5

# -------------------------------------------------
# LOAD AIRCRAFT CLASS MAPPING
# -------------------------------------------------

CLASS_MAPPING_PATH = "aircraft_dataset_new/class_mapping.json"

with open(CLASS_MAPPING_PATH, "r") as f:
    class_mapping = json.load(f)

# Faster R-CNN uses class 0 for background.
# Dataset class IDs start at 0, so add 1.
id_to_class = {
    class_id + 1: class_name
    for class_name, class_id in class_mapping.items()
}

print(f"Loaded {len(id_to_class)} aircraft classes.")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Running on: {DEVICE}")

# -------------------------------------------------
# 2. LOAD MODEL ARCHITECTURE
# -------------------------------------------------

def load_model(num_classes):

    model = fasterrcnn_mobilenet_v3_large_fpn(weights=None)

    # Match training image resizing
    model.transform.min_size = (512,)
    model.transform.max_size = 512

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes
    )

    model.rpn.pre_nms_top_n_test = 500
    model.rpn.post_nms_top_n_test = 300

    return model


print("\nLoading Faster R-CNN model...")

model = load_model(NUM_CLASSES)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

# Strict loading to detect architecture mismatches
result = model.load_state_dict(checkpoint, strict=True)

print("Missing keys:", result.missing_keys)
print("Unexpected keys:", result.unexpected_keys)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!")

# -------------------------------------------------
# 3. IMAGE TRANSFORMATION
# -------------------------------------------------

# Keep original image dimensions.
# Faster R-CNN performs its own internal resizing.

transform = transforms.Compose([
    transforms.ToTensor()
])

# -------------------------------------------------
# 4. VALIDATE IMAGE DIRECTORY
# -------------------------------------------------

if not os.path.isdir(IMAGE_DIR):
    raise RuntimeError(f"Image directory not found: {IMAGE_DIR}")

image_files = sorted([
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

if len(image_files) == 0:
    raise RuntimeError("No images found in validation folder!")

print(f"\nFound {len(image_files)} images.")

# -------------------------------------------------
# 5. RUN INFERENCE
# -------------------------------------------------

total_detections = 0

print("\nStarting aircraft detection...\n")

for filename in image_files[:MAX_IMAGES]:

    image_path = os.path.join(IMAGE_DIR, filename)

    image = Image.open(image_path).convert("RGB")

    original_width, original_height = image.size

    img_tensor = transform(image).to(DEVICE)

    with torch.no_grad():

        predictions = model([img_tensor])

    boxes = predictions[0]["boxes"]
    scores = predictions[0]["scores"]
    labels = predictions[0]["labels"]

    # -------------------------------------------------
    # CONFIDENCE DIAGNOSTICS
    # -------------------------------------------------

    print("------------------------------------")
    print(f"Image: {filename}")
    print(f"Image dimensions: {original_width} x {original_height}")

    if len(scores) > 0:

        print(f"Maximum confidence: {scores.max().item():.4f}")
        print(f"Minimum confidence: {scores.min().item():.4f}")
        print(f"Total predictions: {len(scores)}")

        print("Top 10 confidence scores:")
        print(scores[:10].tolist())

    else:

        print("No predictions returned by model.")

    # -------------------------------------------------
    # DRAW DETECTIONS
    # -------------------------------------------------

    draw = ImageDraw.Draw(image)

    detections = 0

    for box, score, label in zip(boxes, scores, labels):

        confidence = score.item()

        if confidence >= CONF_THRESHOLD:

            detections += 1

            x1, y1, x2, y2 = box.tolist()

            # Draw aircraft bounding box
            draw.rectangle(
                [x1, y1, x2, y2],
                outline="red",
                width=3
            )

            # Display class ID and confidence
            class_name = id_to_class.get(label.item(), "Unknown")

            text = f"{class_name} | {confidence:.2f}"

            draw.text(
                (x1, max(0, y1 - 15)),
                text,
                fill="red"
            )

    total_detections += detections

    # -------------------------------------------------
    # SAVE RESULTS
    # -------------------------------------------------

    output_path = os.path.join(
        OUTPUT_DIR,
        f"result_{filename}"
    )

    image.save(output_path)

    print(f"Total predictions: {detections}")
    print(f"Saved: {output_path}\n")

# -------------------------------------------------
# 6. FINAL SUMMARY
# -------------------------------------------------

print("====================================")
print("INFERENCE COMPLETED")
print("====================================")

print(f"Images processed: {min(len(image_files), MAX_IMAGES)}")
print(f"Total aircraft detections: {total_detections}")
print(f"Results directory: {OUTPUT_DIR}")

print("====================================")
