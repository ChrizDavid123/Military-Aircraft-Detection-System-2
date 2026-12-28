
import os
import csv
import json
import shutil
from collections import defaultdict, Counter
from PIL import Image

# =================================================
# 1. CONFIGURATION
# =================================================

RAW_ROOT = "military aircraft dataset"

IMAGE_DIR = os.path.join(RAW_ROOT, "dataset")

CSV_PATH = os.path.join(
    RAW_ROOT,
    "labels_with_split.csv"
)

OUTPUT_DIR = "aircraft_dataset_new"

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]

# Accept only small dimension discrepancies
MAX_DIMENSION_DIFFERENCE = 5

# Prevent accidental mixing with an older dataset
if os.path.exists(OUTPUT_DIR):
    raise RuntimeError(
        f"{OUTPUT_DIR} already exists. "
        "Rename or remove it before running this script."
    )

# =================================================
# 2. LOAD MASTER CSV
# =================================================

print("==========================================")
print("MILITARY AIRCRAFT DATASET PREPARATION")
print("==========================================")

if not os.path.isfile(CSV_PATH):
    raise FileNotFoundError(CSV_PATH)

if not os.path.isdir(IMAGE_DIR):
    raise FileNotFoundError(IMAGE_DIR)

annotations = defaultdict(list)

class_names = set()
split_counts = Counter()

missing_images = []
invalid_boxes = []
large_dimension_mismatches = []

print("\nReading master CSV...")

with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:

    reader = csv.DictReader(file)

    required_columns = {
        "filename", "width", "height", "class",
        "xmin", "ymin", "xmax", "ymax", "split"
    }

    if not required_columns.issubset(reader.fieldnames or []):
        raise ValueError("CSV is missing required columns.")

    for row in reader:

        filename = row["filename"].strip()
        aircraft_class = row["class"].strip()
        split = row["split"].strip().lower()

        if not filename or not aircraft_class:
            continue

        # Normalize split names
        if split == "validation":
            split = "val"
        elif split == "training":
            split = "train"
        elif split == "testing":
            split = "test"

        if split not in ["train", "val", "test"]:
            raise ValueError(
                f"Unexpected split '{split}' for {filename}"
            )

        try:
            width = int(row["width"])
            height = int(row["height"])

            xmin = float(row["xmin"])
            ymin = float(row["ymin"])
            xmax = float(row["xmax"])
            ymax = float(row["ymax"])

        except (ValueError, TypeError):
            invalid_boxes.append(filename)
            continue

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Invalid image dimensions: {filename}"
            )

        # Validate bounding boxes against CSV dimensions
        if not (
            0 <= xmin < xmax <= width
            and 0 <= ymin < ymax <= height
        ):
            invalid_boxes.append(filename)
            continue

        # Check metadata consistency for repeated image entries
        if filename in annotations:

            existing = annotations[filename][0]

            if (
                existing["split"] != split
                or existing["width"] != width
                or existing["height"] != height
            ):
                raise ValueError(
                    f"Inconsistent metadata for {filename}"
                )

        annotations[filename].append({
            "class": aircraft_class,
            "width": width,
            "height": height,
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "split": split
        })

        class_names.add(aircraft_class)

print(f"Images with annotations: {len(annotations)}")
print(f"Aircraft categories: {len(class_names)}")

# =================================================
# 3. CREATE CLASS MAPPING
# =================================================

sorted_classes = sorted(class_names)

class_mapping = {
    name: index
    for index, name in enumerate(sorted_classes)
}

print("\nAircraft class mapping:")

for name, index in class_mapping.items():
    print(f"{index}: {name}")

# =================================================
# 4. CREATE OUTPUT DIRECTORIES
# =================================================

splits = ["train", "val", "test"]

for split in splits:

    os.makedirs(
        os.path.join(OUTPUT_DIR, split, "images"),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(OUTPUT_DIR, split, "labels"),
        exist_ok=True
    )

# =================================================
# 5. PROCESS IMAGES AND CONVERT ANNOTATIONS
# =================================================

print("\nProcessing aircraft images...")

processed_images = Counter()
processed_boxes = Counter()
class_distribution = Counter()

small_mismatches = 0
processed_count = 0

for filename, objects in annotations.items():

    # Locate original image
    image_path = None

    for extension in IMAGE_EXTENSIONS:

        candidate = os.path.join(
            IMAGE_DIR,
            filename + extension
        )

        if os.path.isfile(candidate):
            image_path = candidate
            break

    if image_path is None:
        missing_images.append(filename)
        continue

    split = objects[0]["split"]

    csv_width = objects[0]["width"]
    csv_height = objects[0]["height"]

    # Read actual image dimensions
    try:
        with Image.open(image_path) as image:
            actual_width, actual_height = image.size

    except Exception as error:
        print(f"Could not open image {filename}: {error}")
        missing_images.append(filename)
        continue

    # Check dimension mismatch
    if (
        actual_width != csv_width
        or actual_height != csv_height
    ):

        width_diff = abs(actual_width - csv_width)
        height_diff = abs(actual_height - csv_height)

        if (
            width_diff <= MAX_DIMENSION_DIFFERENCE
            and height_diff <= MAX_DIMENSION_DIFFERENCE
        ):

            small_mismatches += 1

            scale_x = actual_width / csv_width
            scale_y = actual_height / csv_height

            # Scale every bounding box for this image
            for obj in objects:

                obj["xmin"] *= scale_x
                obj["xmax"] *= scale_x
                obj["ymin"] *= scale_y
                obj["ymax"] *= scale_y

        else:

            large_dimension_mismatches.append(filename)
            continue

    # Use actual image dimensions from this point onward
    width = actual_width
    height = actual_height

    # Verify boxes after scaling
    valid_objects = []

    for obj in objects:

        xmin = obj["xmin"]
        ymin = obj["ymin"]
        xmax = obj["xmax"]
        ymax = obj["ymax"]

        if (
            0 <= xmin < xmax <= width
            and 0 <= ymin < ymax <= height
        ):
            valid_objects.append(obj)

        else:
            invalid_boxes.append(filename)

    if not valid_objects:
        continue

    # Copy image
    output_image = os.path.join(
        OUTPUT_DIR,
        split,
        "images",
        os.path.basename(image_path)
    )

    shutil.copy2(image_path, output_image)

    # Create YOLO annotation
    label_filename = filename + ".txt"

    output_label = os.path.join(
        OUTPUT_DIR,
        split,
        "labels",
        label_filename
    )

    with open(output_label, "w", encoding="utf-8") as label_file:

        for obj in valid_objects:

            class_id = class_mapping[obj["class"]]

            xmin = obj["xmin"]
            ymin = obj["ymin"]
            xmax = obj["xmax"]
            ymax = obj["ymax"]

            # Convert pixel coordinates to normalized YOLO format
            x_center = ((xmin + xmax) / 2) / width
            y_center = ((ymin + ymax) / 2) / height

            box_width = (xmax - xmin) / width
            box_height = (ymax - ymin) / height

            label_file.write(
                f"{class_id} "
                f"{x_center:.8f} "
                f"{y_center:.8f} "
                f"{box_width:.8f} "
                f"{box_height:.8f}\n"
            )

            processed_boxes[split] += 1
            class_distribution[obj["class"]] += 1

    processed_images[split] += 1
    processed_count += 1

    if processed_count % 500 == 0:
        print(f"Processed {processed_count} images...")

# =================================================
# 6. SAVE CLASS MAPPING
# =================================================

mapping_path = os.path.join(
    OUTPUT_DIR,
    "class_mapping.json"
)

with open(mapping_path, "w", encoding="utf-8") as file:

    json.dump(
        class_mapping,
        file,
        indent=4
    )

# =================================================
# 7. GENERATE DATASET REPORT
# =================================================

report_path = os.path.join(
    OUTPUT_DIR,
    "dataset_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("MILITARY AIRCRAFT DATASET REPORT\n")
    file.write("================================\n\n")

    file.write(f"Total categories: {len(class_mapping)}\n\n")

    file.write("SPLIT SUMMARY\n")

    for split in splits:

        file.write(
            f"{split}: "
            f"{processed_images[split]} images | "
            f"{processed_boxes[split]} aircraft annotations\n"
        )

    file.write("\nCLASS DISTRIBUTION\n")

    for name in sorted(class_distribution):

        file.write(
            f"{name}: {class_distribution[name]}\n"
        )

    file.write("\nDATASET ISSUES\n")

    file.write(
        f"Small dimension mismatches accepted: {small_mismatches}\n"
    )

    file.write(
        f"Large dimension mismatches skipped: "
        f"{len(large_dimension_mismatches)}\n"
    )

    file.write(
        f"Missing or unreadable images: {len(missing_images)}\n"
    )

    file.write(
        f"Invalid bounding boxes: {len(invalid_boxes)}\n"
    )

    file.write("\nMISSING IMAGE FILES\n")

    for name in missing_images:
        file.write(name + "\n")

    file.write("\nLARGE DIMENSION MISMATCHES\n")

    for name in large_dimension_mismatches:
        file.write(name + "\n")

    file.write("\nINVALID BOUNDING BOXES\n")

    for name in invalid_boxes:
        file.write(name + "\n")

# =================================================
# 8. FINAL SUMMARY
# =================================================

print("\n==========================================")
print("DATASET PREPARATION COMPLETED")
print("==========================================")

for split in splits:

    print(
        f"{split.upper()}: "
        f"{processed_images[split]} images | "
        f"{processed_boxes[split]} aircraft"
    )

print(f"\nTotal categories: {len(class_mapping)}")
print(f"Small mismatches accepted: {small_mismatches}")
print(f"Large mismatches skipped: {len(large_dimension_mismatches)}")
print(f"Missing images: {len(missing_images)}")
print(f"Invalid boxes: {len(invalid_boxes)}")

print(f"\nOutput directory: {OUTPUT_DIR}")
print(f"Class mapping: {mapping_path}")
print(f"Dataset report: {report_path}")

print("\n==========================================")
