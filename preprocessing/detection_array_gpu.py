import os
import json
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from dataclasses import dataclass
from typing import List, Optional, Dict
from tqdm import tqdm
import h5py
import torch

# Check for GPU availability
def setup_gpu():
    """Setup GPU device and return device info"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"✓ GPU detected: {gpu_name}")
        print(f"  GPU Memory: {gpu_memory:.2f} GB")
        print(f"  CUDA Version: {torch.version.cuda}")
        return device, True
    else:
        print("⚠ No GPU detected, falling back to CPU")
        return torch.device('cpu'), False

# Setup GPU
device, use_gpu = setup_gpu()

# Try to import CuPy for GPU-accelerated operations (optional)
try:
    import cupy as cp
    CUPY_AVAILABLE = True
    print("✓ CuPy available - will use GPU for heatmap generation")
except ImportError:
    CUPY_AVAILABLE = False
    print("⚠ CuPy not available - heatmap generation will use CPU (install with: pip install cupy-cuda11x)")

# Constants
FPS = 25
SECONDS_BEFORE = 1
SECONDS_AFTER = 1
TOTAL_FRAMES = int((SECONDS_BEFORE + SECONDS_AFTER) * FPS)  # 50 frames for ±1 second
FRAME_SAMPLE_RATE = 5  # Store every 5th frame, so 10 frames per event (50/5 = 10)

data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
processed_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed")
labels_file = 'Labels-ball.json'
video1_file = '1_720p.mkv'
video2_file = '2_720p.mkv'

# YOLO class mappings (standard COCO classes)
CLASS_PERSON = 0
CLASS_SPORTS_BALL = 32

@dataclass
class Detection:
    xywh: List[float]
    xyxy: List[float]
    class_id: int
    class_name: str
    confidence: float
    tracker_id: Optional[int] = None

def create_spatial_heatmap(positions, confidences, width, height, grid_size=(64, 64), sigma=2.0):
    """
    Convert coordinate positions to spatial heatmaps suitable for 3D CNNs.
    GPU-accelerated version using CuPy if available.
    
    Args:
        positions: (T, 2) or (T, N, 2) array of (x, y) coordinates
        confidences: (T,) or (T, N) array of confidence scores
        width: Original video width
        height: Original video height
        grid_size: Output grid size (H, W) for the heatmap
        sigma: Gaussian blur radius for heatmap
    
    Returns:
        heatmap: (T, H, W) or (T, N, H, W) array of spatial heatmaps
    """
    grid_h, grid_w = grid_size
    scale_x = grid_w / width
    scale_y = grid_h / height
    
    # Use CuPy if available and using GPU
    if CUPY_AVAILABLE and use_gpu:
        xp = cp
        # Convert to CuPy arrays
        positions = cp.asarray(positions)
        confidences = cp.asarray(confidences)
    else:
        xp = np
    
    # Handle 2D case (ball): (T, 2)
    if len(positions.shape) == 2 and positions.shape[1] == 2:
        T = positions.shape[0]
        heatmap = xp.zeros((T, grid_h, grid_w), dtype=xp.float32)
        
        for t in range(T):
            if not xp.isnan(positions[t, 0]):
                x, y = positions[t]
                # Scale to grid coordinates
                grid_x = int(float(x) * scale_x)
                grid_y = int(float(y) * scale_y)
                
                # Clamp to valid range
                grid_x = max(0, min(grid_w - 1, grid_x))
                grid_y = max(0, min(grid_h - 1, grid_y))
                
                # Create Gaussian heatmap
                y_coords, x_coords = xp.ogrid[:grid_h, :grid_w]
                gaussian = xp.exp(-((x_coords - grid_x)**2 + (y_coords - grid_y)**2) / (2 * sigma**2))
                conf = float(confidences[t]) if not xp.isnan(confidences[t]) else 0.0
                heatmap[t] = gaussian * conf
        
        # Convert back to numpy if using CuPy
        if CUPY_AVAILABLE and use_gpu:
            return cp.asnumpy(heatmap)
        return heatmap
    
    # Handle 3D case (players): (T, N, 2)
    elif len(positions.shape) == 3 and positions.shape[2] == 2:
        T, N = positions.shape[:2]
        heatmap = xp.zeros((T, N, grid_h, grid_w), dtype=xp.float32)
        
        for t in range(T):
            for n in range(N):
                if not xp.isnan(positions[t, n, 0]):
                    x, y = positions[t, n]
                    # Scale to grid coordinates
                    grid_x = int(float(x) * scale_x)
                    grid_y = int(float(y) * scale_y)
                    
                    # Clamp to valid range
                    grid_x = max(0, min(grid_w - 1, grid_x))
                    grid_y = max(0, min(grid_h - 1, grid_y))
                    
                    # Create Gaussian heatmap
                    y_coords, x_coords = xp.ogrid[:grid_h, :grid_w]
                    gaussian = xp.exp(-((x_coords - grid_x)**2 + (y_coords - grid_y)**2) / (2 * sigma**2))
                    conf = float(confidences[t, n]) if not xp.isnan(confidences[t, n]) else 0.0
                    heatmap[t, n] = gaussian * conf
        
        # Convert back to numpy if using CuPy
        if CUPY_AVAILABLE and use_gpu:
            return cp.asnumpy(heatmap)
        return heatmap
    
    else:
        raise ValueError(f"Unsupported positions shape: {positions.shape}")

def process_event_clip(video_path, start_frame, end_frame, yolo_model, fps, video_width, video_height, 
                      create_heatmaps=True, heatmap_grid_size=None):
    """
    Process a clip of frames with detection and tracking using GPU acceleration.
    Returns trajectory data as numpy arrays, optionally with spatial heatmaps for 3D CNNs.
    
    Args:
        create_heatmaps: If True, also generate spatial heatmaps suitable for 3D feature encoders
        heatmap_grid_size: (H, W) size of the heatmap grid. If None, automatically calculates 
                          to maintain video aspect ratio (default: 128 width, height proportional)
                          For 16:9 video: results in 128×72 grid (9,216 pixels)
    
    Returns:
        dict with keys:
            - 'ball_positions': (T, 2) array of (x_center, y_center) for ball, NaN if not detected
            - 'ball_confidences': (T,) array of confidence scores
            - 'ball_heatmap': (T, H, W) spatial heatmap for ball (if create_heatmaps=True)
            - 'ball_track_id': int or None
            - 'player_positions': (T, N, 2) array where N is max players, NaN if not present
            - 'player_confidences': (T, N) array
            - 'player_heatmap': (T, N, H, W) spatial heatmap for players (if create_heatmaps=True)
            - 'player_track_ids': (N,) array of unique track IDs
            - 'num_frames': int
            - 'video_width': int
            - 'video_height': int
    """
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        return None
    
    # Get video properties
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate heatmap grid size maintaining aspect ratio
    if heatmap_grid_size is None:
        # Target width for heatmap (128 gives good resolution while maintaining aspect ratio)
        # For 16:9 video: 128×72 = 9,216 pixels (vs 64×36 = 2,304 pixels)
        target_width = 128
        # Calculate height to maintain aspect ratio
        aspect_ratio = height / width
        target_height = int(target_width * aspect_ratio)
        # Ensure minimum size
        if target_height < 64:
            target_height = 64
            target_width = int(target_height / aspect_ratio)
        heatmap_grid_size = (target_height, target_width)  # (H, W)
    
    # Adjust end_frame if needed
    end_frame = min(end_frame, total_frames - 1)
    
    # Skip if not enough frames
    if end_frame - start_frame < 10:
        video.release()
        return None
    
    # Process frames sequentially (faster than random access)
    video.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames_to_process = end_frame - start_frame + 1
    
    # Initialize data structures
    ball_positions = []  # List of (x, y) tuples or None
    ball_confidences = []
    ball_track_id = None
    
    # Track all unique player IDs across frames
    player_track_ids_set = set()
    player_data_per_frame = []  # List of dicts: {track_id: (x, y, conf)}
    
    # Process each frame (all frames processed for tracking, but only every 5th frame stored)
    for frame_idx in range(frames_to_process):
        ret, frame = video.read()
        if not ret:
            break
        
        # Two-stage detection: First detect ball with very low confidence, then players
        # This ensures ball is always detected even when overlapping with players
        
        # Stage 1: Ball detection with VERY low confidence and larger image size
        # Use tracking to maintain consistent ball ID across frames
        # GPU acceleration is handled automatically by YOLO when device='cuda'
        ball_tracker_results = yolo_model.track(
            frame,
            verbose=False,
            conf=0.05,  # Very low confidence for ball detection
            iou=0.3,  # Lower NMS to avoid suppressing ball when overlapping with players
            imgsz=1280,  # Larger image size for better small ball detection
            tracker="bytetrack.yaml",
            persist=True,  # Maintain track IDs across frames
            classes=[CLASS_SPORTS_BALL],  # Only detect ball
            device=device  # Use GPU if available
        )
        
        # Also run a separate predict pass with even lower confidence as backup
        ball_results = yolo_model.predict(
            frame,
            verbose=False,
            conf=0.03,  # Extremely low confidence as backup
            iou=0.2,  # Very low NMS
            imgsz=1280,
            classes=[CLASS_SPORTS_BALL],
            device=device  # Use GPU if available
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
            classes=[CLASS_PERSON],  # Only detect players
            device=device  # Use GPU if available
        )
        
        # Only store data from every 5th frame
        if frame_idx % FRAME_SAMPLE_RATE == 0:
            # Process ball detection
            ball_detections = []
            current_ball_track_id = None
            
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
                        current_ball_track_id = int(boxes.id[best_idx].cpu().numpy())
                    
                    # Calculate center coordinates
                    center_x = (x1 + x2) / 2.0
                    center_y = (y1 + y2) / 2.0
                    
                    ball_detections.append({
                        'center': (center_x, center_y),
                        'conf': best_conf,
                        'track_id': current_ball_track_id
                    })
            
            # Fallback: use predict results if tracker didn't find ball
            if not ball_detections and len(ball_results) > 0 and ball_results[0].boxes is not None:
                boxes = ball_results[0].boxes
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    
                    # Calculate center coordinates
                    center_x = (x1 + x2) / 2.0
                    center_y = (y1 + y2) / 2.0
                    
                    ball_detections.append({
                        'center': (center_x, center_y),
                        'conf': conf,
                        'track_id': None
                    })
            
            # Store ball position (use best detection if available)
            if ball_detections:
                # Sort by confidence and take the best one
                ball_detections.sort(key=lambda x: x['conf'], reverse=True)
                best_ball = ball_detections[0]
                ball_positions.append(best_ball['center'])
                ball_confidences.append(best_ball['conf'])
                if ball_track_id is None:
                    ball_track_id = best_ball.get('track_id')
            else:
                # No ball detected in this frame
                ball_positions.append(None)
                ball_confidences.append(0.0)
            
            # Process player detections
            player_frame_data = {}
            if len(player_results) > 0 and player_results[0].boxes is not None:
                boxes = player_results[0].boxes
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    track_id = None
                    if boxes.id is not None and len(boxes.id) > i:
                        track_id = int(boxes.id[i].cpu().numpy())
                        player_track_ids_set.add(track_id)
                    
                    # Calculate center coordinates
                    center_x = (x1 + x2) / 2.0
                    center_y = (y1 + y2) / 2.0
                    
                    if track_id is not None:
                        player_frame_data[track_id] = {
                            'center': (center_x, center_y),
                            'conf': conf
                        }
            
            player_data_per_frame.append(player_frame_data)
        else:
            # Still need to track players across all frames to get complete track_id set
            if len(player_results) > 0 and player_results[0].boxes is not None:
                boxes = player_results[0].boxes
                for i in range(len(boxes)):
                    if boxes.id is not None and len(boxes.id) > i:
                        track_id = int(boxes.id[i].cpu().numpy())
                        player_track_ids_set.add(track_id)
    
    video.release()
    
    # Clear GPU cache periodically to prevent memory issues
    if use_gpu:
        torch.cuda.empty_cache()
    
    # Convert to numpy arrays
    num_frames = len(ball_positions)
    
    # Ball data: (T, 2) array
    ball_pos_array = np.full((num_frames, 2), np.nan, dtype=np.float32)
    for i, pos in enumerate(ball_positions):
        if pos is not None:
            ball_pos_array[i] = pos
    
    ball_conf_array = np.array(ball_confidences, dtype=np.float32)
    
    # Player data: need to create fixed-size arrays
    # Get all unique track IDs and sort them
    all_player_track_ids = sorted(list(player_track_ids_set))
    num_players = len(all_player_track_ids)
    
    # Create mapping from track_id to index
    track_id_to_idx = {tid: idx for idx, tid in enumerate(all_player_track_ids)}
    
    # Player positions: (T, N, 2) where N is number of unique players
    player_pos_array = np.full((num_frames, num_players, 2), np.nan, dtype=np.float32)
    player_conf_array = np.full((num_frames, num_players), np.nan, dtype=np.float32)
    
    for frame_idx, frame_data in enumerate(player_data_per_frame):
        for track_id, data in frame_data.items():
            if track_id in track_id_to_idx:
                player_idx = track_id_to_idx[track_id]
                player_pos_array[frame_idx, player_idx] = data['center']
                player_conf_array[frame_idx, player_idx] = data['conf']
    
    result = {
        'ball_positions': ball_pos_array,  # (T, 2)
        'ball_confidences': ball_conf_array,  # (T,)
        'ball_track_id': ball_track_id,
        'player_positions': player_pos_array,  # (T, N, 2)
        'player_confidences': player_conf_array,  # (T, N)
        'player_track_ids': np.array(all_player_track_ids, dtype=np.int32),  # (N,)
        'num_frames': num_frames,
        'video_width': width,
        'video_height': height
    }
    
    # Generate spatial heatmaps for 3D feature encoders (GPU-accelerated if CuPy available)
    if create_heatmaps:
        result['ball_heatmap'] = create_spatial_heatmap(
            ball_pos_array, ball_conf_array, width, height, heatmap_grid_size
        )  # (T, H, W)
        
        result['player_heatmap'] = create_spatial_heatmap(
            player_pos_array, player_conf_array, width, height, heatmap_grid_size
        )  # (T, N, H, W)
    
    return result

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

# Load YOLO model - using GPU if available
# For better accuracy but slower: use "yolov8m.pt" or "yolov8l.pt"
print("\n" + "="*60)
print("Loading YOLO model...")
if use_gpu:
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    # You can use a larger model on GPU for better accuracy
    yolo_model = YOLO("yolov8n.pt")  # Can upgrade to yolov8m.pt or yolov8l.pt for better accuracy
    yolo_model.to(device)  # Move model to GPU
else:
    yolo_model = YOLO("yolov8n.pt")  # Using nano model for speed
print("Using Ultralytics built-in ByteTrack tracker")
if use_gpu:
    print("Note: GPU acceleration enabled - YOLO inference will be faster")
    print("      Consider using yolov8m.pt or yolov8l.pt for better accuracy (GPU can handle it)")
else:
    print("Note: Using yolov8n.pt for speed. For better accuracy, use yolov8m.pt or yolov8l.pt")
print("="*60)

# Create output file for incremental saving
output_dir = Path(processed_dir)
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "all_events.h5"

# Initialize HDF5 file for incremental saving
print(f"\nCreating output file: {output_file}")
h5_file = h5py.File(str(output_file), 'w')
event_counter = 0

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
    
    # Get video dimensions (assume both videos have same dimensions)
    temp_video = cv2.VideoCapture(video1_file_path)
    video_width = int(temp_video.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(temp_video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    temp_video.release()
    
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
        
        # Process the clip to get trajectory data (with heatmaps for 3D CNNs)
        # heatmap_grid_size=None means it will automatically maintain aspect ratio
        result = process_event_clip(
            video_path, start_frame, end_frame, yolo_model, FPS, video_width, video_height,
            create_heatmaps=True, heatmap_grid_size=None
        )
        
        if result is None:
            continue
        
        # Create unique instance ID
        instance_id = instance_counters[event_type]
        instance_counters[event_type] += 1
        
        # Save event immediately to HDF5 file (incremental)
        event_group = h5_file.create_group(f'event_{event_counter}')
        
        # Save metadata
        event_group.attrs['event_type'] = event_type
        event_group.attrs['half'] = half
        event_group.attrs['timestamp'] = timestamp
        event_group.attrs['game_dir'] = game_dir
        event_group.attrs['instance_id'] = instance_id
        event_group.attrs['num_frames'] = result['num_frames']
        event_group.attrs['video_width'] = result['video_width']
        event_group.attrs['video_height'] = result['video_height']
        event_group.attrs['ball_track_id'] = result['ball_track_id'] if result['ball_track_id'] is not None else -1
        
        # Save arrays
        event_group.create_dataset('ball_positions', data=result['ball_positions'], compression='gzip')
        event_group.create_dataset('ball_confidences', data=result['ball_confidences'], compression='gzip')
        event_group.create_dataset('player_positions', data=result['player_positions'], compression='gzip')
        event_group.create_dataset('player_confidences', data=result['player_confidences'], compression='gzip')
        event_group.create_dataset('player_track_ids', data=result['player_track_ids'], compression='gzip')
        
        # Save heatmaps if they were generated
        if 'ball_heatmap' in result:
            event_group.create_dataset('ball_heatmap', data=result['ball_heatmap'], compression='gzip')
            event_group.create_dataset('player_heatmap', data=result['player_heatmap'], compression='gzip')
        
        # Flush to disk to ensure data is written immediately
        h5_file.flush()
        
        event_counter += 1
        print(f"Saved {event_type} - half {half}, {timestamp} (instance {instance_id}) [Event {event_counter}]")
        
        # Periodic GPU memory cleanup
        if use_gpu and event_counter % 10 == 0:
            torch.cuda.empty_cache()

# Close HDF5 file
h5_file.close()
print(f"\n✓ File closed: {output_file}")
print(f"  Total events saved: {event_counter}")
if output_file.exists():
    print(f"  File size: {output_file.stat().st_size / (1024*1024):.2f} MB")

# Final GPU memory cleanup
if use_gpu:
    torch.cuda.empty_cache()
    print(f"\nGPU Memory Status:")
    print(f"  Allocated: {torch.cuda.memory_allocated(0) / (1024**3):.2f} GB")
    print(f"  Reserved: {torch.cuda.memory_reserved(0) / (1024**3):.2f} GB")

print(f"\nProcessing complete! Processed {sum(instance_counters.values())} instances across {len(instance_counters)} event types.")
print(f"\nNote: Data is downsampled - storing every {FRAME_SAMPLE_RATE}th frame (10 frames per event instead of 50)")
print("\nData format:")
print("  - ball_positions: (T, 2) array of (x_center, y_center) coordinates, NaN if not detected")
print("    T = 10 frames (downsampled from 50)")
print("  - ball_confidences: (T,) array of confidence scores")
print("  - ball_heatmap: (T, H, W) spatial heatmap for 3D CNNs - Gaussian heatmaps of ball positions")
print("    Shape: (10, H, W) where H×W maintains video aspect ratio (e.g., 72×128 for 16:9 video)")
print("  - player_positions: (T, N, 2) array where N is number of unique players, NaN if not present")
print("    Shape: (10, N, 2)")
print("  - player_confidences: (T, N) array of confidence scores")
print("  - player_heatmap: (T, N, H, W) spatial heatmap for 3D CNNs - Gaussian heatmaps per player")
print("    Shape: (10, N, H, W) where H×W maintains video aspect ratio")
print("  - player_track_ids: (N,) array mapping player index to track ID")
print("\nTo load the data:")
print("  import h5py")
print("  ")
print("  # Open HDF5 file")
print("  f = h5py.File('all_events.h5', 'r')")
print("  ")
print("  # Get number of events")
print("  num_events = len([k for k in f.keys() if k.startswith('event_')])")
print("  ")
print("  # Access individual event:")
print("  event_group = f['event_0']")
print("  ball_pos = event_group['ball_positions'][:]  # Shape: (10, 2)")
print("  ball_heatmap = event_group['ball_heatmap'][:]  # Shape: (10, H, W)")
print("  player_pos = event_group['player_positions'][:]  # Shape: (10, num_players, 2)")
print("  player_heatmap = event_group['player_heatmap'][:]  # Shape: (10, num_players, H, W)")
print("  event_type = event_group.attrs['event_type']  # e.g., 'GOAL', 'PASS', etc.")
print("  ")
print("  # Iterate through all events:")
print("  for event_key in f.keys():")
print("      if event_key.startswith('event_'):")
print("          event_group = f[event_key]")
print("          if event_group.attrs['event_type'] == 'GOAL':")
print("              ball_pos = event_group['ball_positions'][:]")
print("              # Process goal event...")
print("  ")
print("  f.close()")
print("\nFor 3D Feature Encoders:")
print("  - Use ball_heatmap (T, H, W) or player_heatmap (T, N, H, W) as input")
print("  - These are spatial-temporal grids suitable for 3D CNNs (e.g., I3D, X3D, SlowFast)")
print("  - Can be stacked: np.stack([ball_heatmap, player_heatmap.sum(axis=1)], axis=-1) -> (T, H, W, 2)")
