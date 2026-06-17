import json
from pathlib import Path

DATA_DIR = Path("/data/aic/shared/datasets")
QUERIES_FILE = DATA_DIR / "queries/queries.jsonl"
KEYFRAMES_DIR = DATA_DIR / "keyframes_1fps"
VIDEOS_DIR = DATA_DIR / "videos"

def load_queries(categories=None):
    """Load queries from jsonl file, optionally filtering by categories."""
    queries = []
    if not QUERIES_FILE.exists():
        print(f"Warning: {QUERIES_FILE} does not exist.")
        return queries
        
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if categories is None or data.get("query_category") in categories:
                queries.append(data)
    return queries

def extract_ground_truth_frames(video_id, start_ms, end_ms):
    """Get list of keyframes within the specified time interval."""
    # Handle folder prefix (e.g. K01_V001 -> Keyframes_K01)
    prefix = video_id.split('_')[0] if '_' in video_id else video_id
    video_frame_dir = KEYFRAMES_DIR / f"Keyframes_{prefix}" / video_id
    
    if not video_frame_dir.exists():
        return []
    
    start_sec = start_ms / 1000.0
    end_sec = end_ms / 1000.0
    
    valid_frames = []
    for frame_file in video_frame_dir.glob("*.jpg"):
        try:
            # Assuming format: videoId_frameIdx.jpg or similar
            sec = int(frame_file.stem.split('_')[-1])
            if start_sec <= sec <= end_sec:
                valid_frames.append(frame_file)
        except Exception:
            pass
            
    # Fallback if parsing failed but directory has files
    if not valid_frames and list(video_frame_dir.glob("*.jpg")):
        valid_frames = list(video_frame_dir.glob("*.jpg"))
        
    return sorted(valid_frames)

def get_video_path(video_id):
    """Return path to video file if it exists."""
    prefix = video_id.split('_')[0] if '_' in video_id else video_id
    video_dir = VIDEOS_DIR / f"Videos_{prefix}"
    
    path = video_dir / f"{video_id}.mp4"
    if path.exists():
        return path
    path = video_dir / f"{video_id}.mkv"
    if path.exists():
        return path
    return None
