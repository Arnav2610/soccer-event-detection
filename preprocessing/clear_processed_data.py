import os
import shutil

# Get the processed data directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
processed_dir = os.path.join(project_root, "data", "processed")

# Event type folders that should be preserved
event_types = [
    'PASS',
    'DRIVE',
    'GOAL',
    'SHOT',
    'CORNER',
    'FREE_KICK',
    'THROW_IN',
    'KICK_OFF',
    'YELLOW_CARD',
    'RED_CARD',
    'SUBSTITUTION',
    'OFFSIDE',
]

# Ensure processed directory exists
os.makedirs(processed_dir, exist_ok=True)

# Ensure all event type folders exist
for event_type in event_types:
    event_dir = os.path.join(processed_dir, event_type)
    os.makedirs(event_dir, exist_ok=True)

# Clear subdirectories inside each event type folder
for event_type in event_types:
    event_dir = os.path.join(processed_dir, event_type)
    if os.path.exists(event_dir):
        for item in os.listdir(event_dir):
            item_path = os.path.join(event_dir, item)
            try:
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                    print(f"Removed subdirectory: {event_type}/{item}")
                else:
                    os.remove(item_path)
                    print(f"Removed file: {event_type}/{item}")
            except Exception as e:
                print(f"Error removing {item_path}: {e}")

print(f"\nCleared all subdirectories from event type folders in {processed_dir}")
