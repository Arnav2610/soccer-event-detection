import os
import json
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from dataclasses import dataclass
from typing import List, Optional
from tqdm import tqdm

# Constants
FPS = 25
SECONDS_BEFORE = 1
SECONDS_AFTER = 1
TOTAL_FRAMES = int((SECONDS_BEFORE + SECONDS_AFTER) * FPS)  # 50 frames for ±1 second

data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
processed_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed")
labels_file = 'Labels-ball.json'
video1_file = '1_720p.mkv'
video2_file = '2_720p.mkv'

# YOLO class mappings (standard COCO classes)
CLASS_PERSON = 0
CLASS_SPORTS_BALL = 32

colors = {
    "person": (255, 0, 0),      # Red for players
    "sports ball": (0, 255, 0),  # Green for ball
}

@dataclass
class Detection:
    xywh: List[float]
    xyxy: List[float]
    class_id: int
    class_name: str
    confidence: float
    tracker_id: Optional[int] = None

    @classmethod
    def from_yolo_results(cls, boxes):
        """Convert YOLO boxes to Detection objects"""
        detections = []
        if boxes is not None and len(boxes) > 0:
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                
                # Only keep person and sports ball
                if cls_id == CLASS_PERSON:
                    class_name = "person"
                elif cls_id == CLASS_SPORTS_BALL:
                    class_name = "sports ball"
                else:
                    continue  # Skip other classes
                
                detections.append(Detection(
                    xywh=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    xyxy=[float(x1), float(y1), float(x2), float(y2)],
                    class_id=cls_id,
                    class_name=class_name,
                    confidence=conf
                ))
        return detections


def draw_detections(image, detections: List[Detection], draw_tracker_id: bool = True):
    """Draw bounding boxes and labels on the image"""
    image = image.copy()
    for det in detections:
        bbox = det.xyxy
        cls = det.class_name
        color = colors.get(cls, (255, 255, 255))
        
        # Draw bounding box
        cv2.rectangle(
            img=image,
            pt1=(int(bbox[0]), int(bbox[1])),
            pt2=(int(bbox[2]), int(bbox[3])),
            color=color,
            thickness=3
        )
        
        # Draw label
        if draw_tracker_id and det.tracker_id is not None:
            label = f"{cls} ID:{det.tracker_id} {det.confidence:.2f}"
        else:
            label = f"{cls} {det.confidence:.2f}"
        
        # Draw background for text
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        )
        cv2.rectangle(
            image,
            (int(bbox[0]), int(bbox[1]) - text_height - baseline - 5),
            (int(bbox[0]) + text_width, int(bbox[1])),
            color,
            -1
        )
        cv2.putText(
            image,
            label,
            (int(bbox[0]), int(bbox[1]) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0) if cls == "sports ball" else (255, 255, 255),
            2
        )
    
    return image

def get_video_writer(output_path, fps, width, height):
    """Create a video writer to save annotated frames"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.VideoWriter(
        str(output_path),
        fourcc=cv2.VideoWriter_fourcc(*"mp4v"),
        fps=fps,
        frameSize=(width, height),
        isColor=True
    )

def process_event_clip(video_path, start_frame, end_frame, yolo_model, fps):
    """Process a clip of frames with detection and tracking using Ultralytics built-in ByteTrack"""
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        return None
    
    # Get video properties
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Adjust end_frame if needed
    end_frame = min(end_frame, total_frames - 1)
    
    # Skip if not enough frames
    if end_frame - start_frame < 10:
        video.release()
        return None
    
    # Create video writer
    output_frames = []
    
    # Process frames sequentially (faster than random access)
    video.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames_to_process = end_frame - start_frame + 1
    
    # Track ball separately with its own tracker
    ball_tracker_results = None
    
    for frame_idx in range(frames_to_process):
        ret, frame = video.read()
        if not ret:
            break
        
        # Two-stage detection: First detect ball with very low confidence, then players
        # This ensures ball is always detected even when overlapping with players
        
        # Stage 1: Ball detection with VERY low confidence and larger image size
        # Use tracking to maintain consistent ball ID across frames
        ball_tracker_results = yolo_model.track(
            frame,
            verbose=False,
            conf=0.05,  # Very low confidence for ball detection
            iou=0.3,  # Lower NMS to avoid suppressing ball when overlapping with players
            imgsz=1280,  # Larger image size for better small ball detection
            tracker="bytetrack.yaml",
            persist=True,  # Maintain track IDs across frames
            classes=[CLASS_SPORTS_BALL]  # Only detect ball
        )
        
        # Also run a separate predict pass with even lower confidence as backup
        ball_results = yolo_model.predict(
            frame,
            verbose=False,
            conf=0.03,  # Extremely low confidence as backup
            iou=0.2,  # Very low NMS
            imgsz=1280,
            classes=[CLASS_SPORTS_BALL]
        )
        
        # Stage 2: Player detection with tracking
        player_results = yolo_model.track(
            frame,
            verbose=False,
            conf=0.15,  # Standard confidence for players
            iou=0.5,  # Standard NMS threshold
            imgsz=640,  # Smaller image size for faster processing
            tracker="bytetrack.yaml",
            persist=True,  # Maintain track IDs across frames
            classes=[CLASS_PERSON]  # Only detect players
        )
        
        # Collect all detections
        detections = []
        
        # Add ball detection - prioritize tracked ball, fallback to highest confidence detection
        ball_detections = []
        ball_track_id = None
        
        # First try to get ball from tracker (maintains consistent ID)
        if ball_tracker_results and len(ball_tracker_results) > 0 and ball_tracker_results[0].boxes is not None:
            boxes = ball_tracker_results[0].boxes
            if len(boxes) > 0:
                # Get the ball with highest confidence from tracker
                best_idx = 0
                best_conf = 0
                for i in range(len(boxes)):
                    conf = float(boxes.conf[i].cpu().numpy())
                    if conf > best_conf:
                        best_conf = conf
                        best_idx = i
                
                x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy()
                if boxes.id is not None and len(boxes.id) > best_idx:
                    ball_track_id = int(boxes.id[best_idx].cpu().numpy())
                
                ball_detections.append({
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'conf': best_conf,
                    'track_id': ball_track_id
                })
        
        # Fallback: use predict results if tracker didn't find ball
        if not ball_detections and len(ball_results) > 0 and ball_results[0].boxes is not None:
            boxes = ball_results[0].boxes
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                ball_detections.append({
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'conf': conf,
                    'track_id': None
                })
        
        # Always include the highest confidence ball detection (there's always one ball)
        if ball_detections:
            # Sort by confidence and take the best one
            ball_detections.sort(key=lambda x: x['conf'], reverse=True)
            best_ball = ball_detections[0]
            detections.append(Detection(
                xywh=[best_ball['bbox'][0], best_ball['bbox'][1], 
                      best_ball['bbox'][2] - best_ball['bbox'][0], 
                      best_ball['bbox'][3] - best_ball['bbox'][1]],
                xyxy=best_ball['bbox'],
                class_id=CLASS_SPORTS_BALL,
                class_name="sports ball",
                confidence=best_ball['conf'],
                tracker_id=best_ball.get('track_id', 9999)  # Use track ID from tracker or default
            ))
        
        # Add player detections with track IDs
        if len(player_results) > 0 and player_results[0].boxes is not None:
            boxes = player_results[0].boxes
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                track_id = None
                if boxes.id is not None and len(boxes.id) > i:
                    track_id = int(boxes.id[i].cpu().numpy())
                
                detections.append(Detection(
                    xywh=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    xyxy=[float(x1), float(y1), float(x2), float(y2)],
                    class_id=CLASS_PERSON,
                    class_name="person",
                    confidence=conf,
                    tracker_id=track_id
                ))
        
        
        # Draw detections
        annotated_frame = draw_detections(frame, detections, draw_tracker_id=True)
        output_frames.append(annotated_frame)
    
    video.release()
    return output_frames, width, height

# Counter for unique instance IDs per event type
instance_counters = {
    'PASS': 0,
    'DRIVE': 0,
    'GOAL': 0,
    'SHOT': 0,
    'CORNER': 0,
    'FREE_KICK': 0,
    'THROW_IN': 0,
    'KICK_OFF': 0,
    'YELLOW_CARD': 0,
    'RED_CARD': 0,
    'SUBSTITUTION': 0,
    'OFFSIDE': 0,
}

# Load YOLO model - using smaller model for speed (yolov8n = nano, yolov8s = small)
# For better accuracy but slower: use "yolov8m.pt" or "yolov8l.pt"
print("Loading YOLO model...")
yolo_model = YOLO("yolov8n.pt")  # Using nano model for speed
print("Using Ultralytics built-in ByteTrack tracker")
print("Note: Using yolov8n.pt for speed. For better accuracy, use yolov8m.pt or yolov8l.pt")

# Loop through data directory
for game_dir in os.listdir(data_dir):
    game_dir_path = os.path.join(data_dir, game_dir)
    
    # Skip if not a directory
    if not os.path.isdir(game_dir_path):
        continue
    
    labels_file_path = os.path.join(game_dir_path, labels_file)
    video1_file_path = os.path.join(game_dir_path, video1_file)
    video2_file_path = os.path.join(game_dir_path, video2_file)
    
    # Skip if required files don't exist
    if not all(os.path.exists(p) for p in [labels_file_path, video1_file_path, video2_file_path]):
        continue
    
    print(f"\nProcessing game: {game_dir}")
    
    # Load labels
    with open(labels_file_path, 'r') as f:
        labels_data = json.load(f)
        labels = labels_data['annotations']
    
    # Process each label
    for label in tqdm(labels, desc=f"Processing {game_dir}"):
        event_type = label['label']
        half, timestamp = label['gameTime'].split(' - ')
        half = int(half)
        
        # Select correct video based on half
        video_path = video1_file_path if half == 1 else video2_file_path
        
        # Parse timestamp
        time_parts = timestamp.split(':')
        total_seconds = int(time_parts[0]) * 60 + int(time_parts[1])
        center_frame = total_seconds * FPS
        
        # Calculate frame range (±1 second)
        start_frame = max(0, center_frame - SECONDS_BEFORE * FPS)
        end_frame = center_frame + SECONDS_AFTER * FPS
        
        # Skip if not enough frames
        if end_frame - start_frame < 10:  # Need at least 10 frames
            continue
        
        # Process the clip (tracker resets automatically for each new clip)
        result = process_event_clip(
            video_path, start_frame, end_frame, yolo_model, FPS
        )
        
        if result is None or len(result[0]) == 0:
            continue
        
        frames, width, height = result
        
        # Create unique instance folder
        instance_id = instance_counters[event_type]
        instance_counters[event_type] += 1
        
        instance_dir = Path(processed_dir) / event_type / f"{instance_id:06d}"
        instance_dir.mkdir(parents=True, exist_ok=True)
        
        # Save video
        output_video_path = instance_dir / "video.mp4"
        video_writer = get_video_writer(output_video_path, FPS, width, height)
        
        for frame in frames:
            video_writer.write(frame)
        
        video_writer.release()
        
        print(f"Saved video for {event_type} - half {half}, {timestamp} -> {output_video_path}")

print(f"\nProcessing complete! Processed {sum(instance_counters.values())} instances across {len(instance_counters)} event types.")

