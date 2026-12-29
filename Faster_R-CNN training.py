
import os
import json
import random
import time

import torch
import torchvision
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.transforms import functional as TF

from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

DATASET_ROOT = "aircraft_dataset_new"

IMAGE_SIZE = 512

BATCH_SIZE = 1
NUM_EPOCHS = 10

LEARNING_RATE = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
MAX_GRAD_NORM = 5.0

# TEST MODE:
# 200 training images and 50 validation images.
#
# For full training in Jupyter, change both values to None.

MAX_TRAIN_SAMPLES = 200
MAX_VAL_SAMPLES = 50

# Keep this True for your initial test.
# Change to False for the full dataset.

TEST_MODE = False

if not TEST_MODE:
    MAX_TRAIN_SAMPLES = None
    MAX_VAL_SAMPLES = None

MODEL_SAVE_PATH = "faster_rcnn_aircraft_smoketest.pth"

CHECKPOINT_DIR = "aircraft_checkpoints"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# CPU thread configuration
torch.set_num_threads(min(os.cpu_count() or 1, 6))

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

# Reproducibility
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 2. LOAD CLASS MAPPING
# ============================================================

MAPPING_PATH = os.path.join(
    DATASET_ROOT,
    "class_mapping.json"
)

if not os.path.isfile(MAPPING_PATH):
    raise FileNotFoundError(
        f"Class mapping not found: {MAPPING_PATH}"
    )

with open(MAPPING_PATH, "r", encoding="utf-8") as file:
    class_mapping = json.load(file)

class_ids = sorted(class_mapping.values())

if class_ids != list(range(len(class_mapping))):
    raise ValueError(
        "Class mapping IDs must be continuous, starting at 0."
    )

# Background is class 0.
# Aircraft classes are 1 through 114.

NUM_CLASSES = len(class_mapping) + 1

print("==========================================")
print("FASTER R-CNN AIRCRAFT DETECTION")
print("==========================================")

print("Device:", DEVICE)
print("Aircraft categories:", len(class_mapping))
print("Total model classes:", NUM_CLASSES)
print("Image size:", IMAGE_SIZE)
print("Epochs:", NUM_EPOCHS)
print("Test mode:", TEST_MODE)


# ============================================================
# 3. DATA LOADER COLLATE FUNCTION
# ============================================================

def collate_fn(batch):
    return tuple(zip(*batch))


# ============================================================
# 4. FASTER R-CNN MODEL
# ============================================================

def get_model(num_classes):

    # Load pretrained COCO Faster R-CNN weights.
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights="DEFAULT"
    )

    # Configure resizing AFTER creating the model.
    # Images are already resized to a maximum dimension
    # of IMAGE_SIZE by our dataset loader.
    model.transform.min_size = (IMAGE_SIZE,)
    model.transform.max_size = IMAGE_SIZE

    # Replace COCO classifier with our aircraft classifier.
    in_features = (
        model.roi_heads.box_predictor.cls_score.in_features
    )

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes
    )

    # Reduce proposal counts to help CPU performance.
    model.rpn.pre_nms_top_n_train = 1000
    model.rpn.post_nms_top_n_train = 500

    model.rpn.pre_nms_top_n_test = 500
    model.rpn.post_nms_top_n_test = 300

    return model


# ============================================================
# 5. AIRCRAFT DATASET
# ============================================================

class AircraftDataset(Dataset):

    def __init__(self, root):

        self.root = root

        self.image_dir = os.path.join(root, "images")
        self.label_dir = os.path.join(root, "labels")

        if not os.path.isdir(self.image_dir):
            raise FileNotFoundError(self.image_dir)

        if not os.path.isdir(self.label_dir):
            raise FileNotFoundError(self.label_dir)

        valid_extensions = (".jpg", ".jpeg", ".png")

        self.imgs = sorted([
            filename
            for filename in os.listdir(self.image_dir)
            if filename.lower().endswith(valid_extensions)
        ])

        if len(self.imgs) == 0:
            raise RuntimeError(
                f"No images found in {self.image_dir}"
            )

        # Check that every image has a label file.
        missing_labels = []

        for img_name in self.imgs:

            label_name = (
                os.path.splitext(img_name)[0] + ".txt"
            )

            label_path = os.path.join(
                self.label_dir,
                label_name
            )

            if not os.path.isfile(label_path):
                missing_labels.append(label_name)

        if missing_labels:

            raise RuntimeError(
                f"Missing {len(missing_labels)} label files. "
                f"First missing file: {missing_labels[0]}"
            )

        print(f"\nImages found: {len(self.imgs)}")
        print("All annotation files found.")

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):

        img_name = self.imgs[idx]

        img_path = os.path.join(
            self.image_dir,
            img_name
        )

        label_name = (
            os.path.splitext(img_name)[0] + ".txt"
        )

        label_path = os.path.join(
            self.label_dir,
            label_name
        )

        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        with Image.open(img_path) as source:

            img = source.convert("RGB")

        original_width, original_height = img.size

        if original_width <= 0 or original_height <= 0:
            raise ValueError(
                f"Invalid image dimensions: {img_name}"
            )

        # ----------------------------------------------------
        # Resize while preserving aspect ratio
        # ----------------------------------------------------

        scale = min(
            IMAGE_SIZE / original_width,
            IMAGE_SIZE / original_height
        )

        new_width = max(
            1,
            round(original_width * scale)
        )

        new_height = max(
            1,
            round(original_height * scale)
        )

        img = img.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        scale_x = new_width / original_width
        scale_y = new_height / original_height

        # ----------------------------------------------------
        # Read YOLO annotations
        # ----------------------------------------------------

        boxes = []
        labels = []

        with open(
            label_path,
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, start=1):

                parts = line.split()

                if not parts:
                    continue

                if len(parts) != 5:
                    raise ValueError(
                        f"Invalid annotation: {label_name}, "
                        f"line {line_number}"
                    )

                try:

                    class_value = float(parts[0])

                    if not class_value.is_integer():
                        raise ValueError(
                            "Class ID must be an integer."
                        )

                    class_id = int(class_value)

                    x_center, y_center, box_width, box_height = (
                        map(float, parts[1:])
                    )

                except ValueError as error:

                    raise ValueError(
                        f"Invalid annotation in {label_name}, "
                        f"line {line_number}: {error}"
                    )

                # Check class ID.
                if not 0 <= class_id < len(class_mapping):
                    raise ValueError(
                        f"Invalid class ID {class_id} "
                        f"in {label_name}"
                    )

                # Check normalized coordinates.
                if not all(
                    0 <= value <= 1
                    for value in (
                        x_center,
                        y_center,
                        box_width,
                        box_height
                    )
                ):
                    raise ValueError(
                        f"Invalid normalized coordinates "
                        f"in {label_name}, line {line_number}"
                    )

                if box_width <= 0 or box_height <= 0:
                    continue

                # Convert normalized YOLO coordinates
                # into original pixel coordinates.

                xmin = (
                    x_center - box_width / 2
                ) * original_width

                ymin = (
                    y_center - box_height / 2
                ) * original_height

                xmax = (
                    x_center + box_width / 2
                ) * original_width

                ymax = (
                    y_center + box_height / 2
                ) * original_height

                # Scale boxes to resized image dimensions.

                xmin *= scale_x
                xmax *= scale_x

                ymin *= scale_y
                ymax *= scale_y

                # Clamp boxes to image boundaries.

                xmin = max(0, min(xmin, new_width))
                ymin = max(0, min(ymin, new_height))

                xmax = max(0, min(xmax, new_width))
                ymax = max(0, min(ymax, new_height))

                if xmax <= xmin or ymax <= ymin:
                    continue

                boxes.append([
                    xmin,
                    ymin,
                    xmax,
                    ymax
                ])

                # Faster R-CNN background is class 0.
                labels.append(class_id + 1)

        # ----------------------------------------------------
        # Convert image and annotations into tensors
        # ----------------------------------------------------

        img_tensor = TF.to_tensor(img).contiguous()

        target = {

            "boxes": torch.tensor(
                boxes,
                dtype=torch.float32
            ).reshape(-1, 4),

            "labels": torch.tensor(
                labels,
                dtype=torch.int64
            )

        }

        if len(target["boxes"]) == 0:
            raise ValueError(
                f"No valid bounding boxes in {label_name}"
            )

        return img_tensor, target


# ============================================================
# 6. CREATE DATASETS
# ============================================================

print("\nLoading training dataset...")

train_dataset = AircraftDataset(
    root=os.path.join(DATASET_ROOT, "train")
)

print("\nLoading validation dataset...")

val_dataset = AircraftDataset(
    root=os.path.join(DATASET_ROOT, "val")
)


# ============================================================
# 7. SELECT DATASET SIZE
# ============================================================

def create_subset(dataset, max_samples, seed=42):

    if max_samples is None:
        return dataset

    sample_count = min(
        max_samples,
        len(dataset)
    )

    rng = random.Random(seed)

    indices = rng.sample(
        range(len(dataset)),
        sample_count
    )

    return Subset(dataset, indices)


train_dataset = create_subset(
    train_dataset,
    MAX_TRAIN_SAMPLES
)

val_dataset = create_subset(
    val_dataset,
    MAX_VAL_SAMPLES,
    seed=SEED + 1
)

print("\nDataset configuration:")
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ============================================================
# 8. CREATE DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)


# ============================================================
# 9. VALIDATION LOSS
# ============================================================

def evaluate_loss(model, data_loader):

    # Torchvision detection models return losses
    # when in training mode and targets are supplied.
    model.train()

    # Prevent BatchNorm running statistics from
    # being updated during validation.
    for module in model.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm
        ):
            module.eval()

    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for images, targets in data_loader:

            images = [
                image.to(DEVICE)
                for image in images
            ]

            targets = [
                {
                    key: value.to(DEVICE)
                    for key, value in target.items()
                }
                for target in targets
            ]

            loss_dict = model(images, targets)

            losses = sum(loss for loss in loss_dict.values())

            if torch.isfinite(losses):

                total_loss += losses.item()
                batches += 1

    # Restore normal training mode.
    model.train()

    if batches == 0:
        return float("nan")

    return total_loss / batches


# ============================================================
# 10. INITIALIZE MODEL
# ============================================================

print("\nLoading pretrained Faster R-CNN model...")

model = get_model(
    num_classes=NUM_CLASSES
)

model.to(DEVICE)

print("Model initialized successfully.")


# ============================================================
# 11. OPTIMIZER AND SCHEDULER
# ============================================================

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE,
    momentum=MOMENTUM,
    weight_decay=WEIGHT_DECAY
)

lr_scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=5,
    gamma=0.1
)


# ============================================================
# 12. TRAINING LOOP
# ============================================================

print("\n==========================================")
print("STARTING AIRCRAFT MODEL TRAINING")
print("==========================================")

training_start = time.time()

for epoch in range(NUM_EPOCHS):

    model.train()

    epoch_loss = 0.0
    processed_batches = 0
    skipped_batches = 0

    epoch_start = time.time()

    print(
        f"\nStarting Epoch {epoch + 1}/{NUM_EPOCHS}"
    )

    for batch_index, (images, targets) in enumerate(train_loader):

        images = [
            image.to(DEVICE)
            for image in images
        ]

        targets = [
            {
                key: value.to(DEVICE)
                for key, value in target.items()
            }
            for target in targets
        ]

        # Forward pass
        loss_dict = model(
            images,
            targets
        )

        losses = sum(
            loss for loss in loss_dict.values()
        )

        # Check loss validity
        if not torch.isfinite(losses):

            print(
                f"WARNING: Invalid loss at batch "
                f"{batch_index + 1}. Skipping."
            )

            optimizer.zero_grad()
            skipped_batches += 1

            continue

        # Backpropagation
        optimizer.zero_grad()

        losses.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAX_GRAD_NORM
        )

        optimizer.step()

        epoch_loss += losses.item()
        processed_batches += 1

        # Display progress
        if (
            batch_index + 1
        ) % 10 == 0 or batch_index == 0:

            print(
                f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
                f"Batch [{batch_index + 1}/{len(train_loader)}] "
                f"Loss: {losses.item():.4f}"
            )

    if processed_batches == 0:
        raise RuntimeError(
            "No training batches were successfully processed."
        )

    # Update learning rate
    lr_scheduler.step()

    average_train_loss = (
        epoch_loss / processed_batches
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    print("\nRunning validation...")

    validation_loss = evaluate_loss(
        model,
        val_loader
    )

    epoch_duration = time.time() - epoch_start

    print("\n------------------------------------------")
    print(f"Epoch {epoch + 1} completed")

    print(
        f"Average training loss: "
        f"{average_train_loss:.4f}"
    )

    print(
        f"Average validation loss: "
        f"{validation_loss:.4f}"
    )

    print(
        f"Processed batches: {processed_batches}"
    )

    print(
        f"Skipped batches: {skipped_batches}"
    )

    print(
        f"Learning rate: "
        f"{optimizer.param_groups[0]['lr']:.6f}"
    )

    print(
        f"Epoch duration: {epoch_duration / 60:.2f} minutes"
    )

    print("------------------------------------------")

    # --------------------------------------------------------
    # Save checkpoint after every epoch
    # --------------------------------------------------------

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"aircraft_checkpoint_epoch_{epoch + 1}.pth"
    )

    torch.save({

        "epoch": epoch + 1,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": lr_scheduler.state_dict(),

        "class_mapping": class_mapping,

        "num_classes": NUM_CLASSES,

        "image_size": IMAGE_SIZE,

        "average_train_loss": average_train_loss,

        "average_validation_loss": validation_loss

    }, checkpoint_path)

    print(f"Checkpoint saved: {checkpoint_path}")


# ============================================================
# 13. SAVE FINAL MODEL
# ============================================================

print("\nSaving final model...")

torch.save(
    model.state_dict(),
    MODEL_SAVE_PATH
)

total_duration = time.time() - training_start


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n==========================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("==========================================")

print("Architecture: Faster R-CNN MobileNetV3-Large-FPN")

print("Aircraft categories:", len(class_mapping))
print("Total model classes:", NUM_CLASSES)

print("Epochs completed:", NUM_EPOCHS)

print("Training images used:", len(train_dataset))
print("Validation images used:", len(val_dataset))

print(
    f"Total training time: "
    f"{total_duration / 60:.2f} minutes"
)

print("Final model saved:", MODEL_SAVE_PATH)
print("Checkpoints saved in:", CHECKPOINT_DIR)

print("==========================================")
