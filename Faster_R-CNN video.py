import torch
import torchvision
import cv2
import os
from PIL import Image
from torchvision import transforms
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# 1. SETUP
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = 'faster_rcnn_aircraft_cpu_final.pth' # Your trained .pth file
VIDEO_PATH = 'Su-34 Assault Fighter Bomber.mp4'           # Your input video
OUTPUT_PATH = 'faster_rcnn_video_result.mp4'
NUM_CLASSES = 97 

def get_model(num_classes):
    # Use the MobileNet version as indicated by your previous size mismatch error
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

# 2. LOAD MODEL
print(f"🔄 Loading Faster R-CNN on {DEVICE}...")
model = get_model(NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE), strict=False)
model.to(DEVICE).eval()

# 3. VIDEO PROCESSING
cap = cv2.VideoCapture(VIDEO_PATH)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

transform = transforms.Compose([transforms.ToTensor()])

print("🎬 Processing video... This will take longer than YOLO.")
frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # OPTIONAL: Skip frames to speed up CPU processing (change 1 to 5 or 10)
    if frame_count % 1 == 0: 
        # Convert OpenCV BGR to RGB
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tensor = transform(img_pil).to(DEVICE).unsqueeze(0)

        with torch.no_grad():
            prediction = model(img_tensor)

        # Draw boxes on the frame
        for box, score in zip(prediction[0]['boxes'], prediction[0]['scores']):
            if score > 0.1: # Confidence threshold
                x1, y1, x2, y2 = box.int().tolist()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Plane: {score:.2f}", (x1, y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    out.write(frame)
    frame_count += 1
    if frame_count % 50 == 0: print(f"Processed {frame_count} frames...")

cap.release()
out.release()
print(f"✅ Video saved as {OUTPUT_PATH}")