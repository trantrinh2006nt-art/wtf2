import os
import cv2
import json
import base64
from openai import OpenAI

# ----------------- CONFIGURATION -----------------
VIDEO_DIR = "dataset/batch/videos/videos_k01"
OUTPUT_FILE = "dataset/queries/synthetic_queries.jsonl"
NUM_FRAMES_PER_VIDEO = 50  # Extract exactly 50 frames per video

API_BASE = "http://selab.nhtlongcs.com:20571/v1"
API_KEY = "14June2026"

PROMPT = """Bạn là một chuyên gia Video AI. Dựa vào hình ảnh được cung cấp, hãy thực hiện nhiệm vụ sau và trả về KẾT QUẢ DUY NHẤT LÀ MỘT CHUỖI JSON HỢP LỆ (Không thêm text giải thích bên ngoài):
{
    "caption": "Mô tả thật chi tiết mọi hành động, bối cảnh, vật thể có trong hình ảnh (tiếng Việt).",
    "entities": ["thực thể 1", "thực thể 2", "hành động"],
    "queries": [
        {"query_category": "ocr", "synthetic_query": "Viết 1 câu truy vấn dạng nhận diện chữ viết (nếu không có chữ thật thì hãy tưởng tượng hoặc mô tả một câu hợp lý cho bối cảnh này)"},
        {"query_category": "attributes_object", "synthetic_query": "Viết 1 câu truy vấn tìm kiếm vật thể hoặc đặc điểm"},
        {"query_category": "scene_description", "synthetic_query": "Viết 1 câu truy vấn mô tả bối cảnh chi tiết"},
        {"query_category": "audio_speech", "synthetic_query": "Viết 1 câu truy vấn âm thanh (tưởng tượng âm thanh phù hợp với cảnh này)"},
        {"query_category": "cinematic_style", "synthetic_query": "Viết 1 câu truy vấn về góc máy, hiệu ứng, màu sắc"},
        {"query_category": "spatial_trajectory", "synthetic_query": "Viết 1 câu truy vấn về quỹ đạo không gian hoặc vị trí"},
        {"query_category": "action_interaction", "synthetic_query": "Viết 1 câu truy vấn về hành động hoặc tương tác"},
        {"query_category": "temporal_frequency", "synthetic_query": "Viết 1 câu truy vấn liên quan đến thời gian hoặc tần suất diễn ra (tưởng tượng)"},
        {"query_category": "emotion_sentiment", "synthetic_query": "Viết 1 câu truy vấn về cảm xúc của nhân vật hoặc không khí cảnh"},
        {"query_category": "causal_reasoning", "synthetic_query": "Viết 1 câu truy vấn suy luận logic hoặc nhân quả (tưởng tượng nguyên nhân/kết quả cho cảnh này)"}
    ]
}"""

def encode_image_to_base64(frame):
    # Resize to reduce payload size and speed up inference
    height, width = frame.shape[:2]
    max_dim = 1024
    if max(height, width) > max_dim:
        scale = max_dim / max(height, width)
        frame = cv2.resize(frame, (int(width * scale), int(height * scale)))
    
    # Encode as JPEG
    _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    base64_img = base64.b64encode(buffer).decode('utf-8')
    return base64_img

def main():
    print("=== SYNTHETIC DATASET GENERATION ===")
    
    # 1. Khởi tạo Client API
    print("[1] Connecting to Mentor's API...")
    try:
        client = OpenAI(base_url=API_BASE, api_key=API_KEY)
        models = client.models.list()
        if not models.data:
            print("Error: The server returned no models.")
            return
        model_id = models.data[0].id
        print(f" => Connected successfully! Using model: {model_id}")
    except Exception as e:
        print(f" => Connection failed: {e}")
        print(" => Please make sure you are running this on a network that can access the API (e.g., Lab VPN).")
        return

    # Lấy danh sách video
    if not os.path.exists(VIDEO_DIR):
        print(f"Error: Video directory not found at {VIDEO_DIR}")
        return
        
    video_files = sorted([f for f in os.listdir(VIDEO_DIR) if f.lower().endswith('.mp4')])
    if not video_files:
        print(f"No .mp4 files found in {VIDEO_DIR}")
        return
        
    print(f"Found {len(video_files)} videos to process.")

    # Đảm bảo thư mục output tồn tại
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f_out:
        for video_filename in video_files:
            video_path = os.path.join(VIDEO_DIR, video_filename)
            video_id = os.path.splitext(video_filename)[0]
            
            print(f"\n[2] Processing Video: {video_filename}")
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"Error: Could not open {video_path}")
                continue
                
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or total_frames <= 0:
                print(f"Error: Invalid FPS or Frame Count for {video_filename}")
                cap.release()
                continue
                
            duration_sec = total_frames / fps
            print(f" => Duration: {duration_sec:.2f}s | FPS: {fps:.2f}")

            # Calculate interval to get exactly NUM_FRAMES_PER_VIDEO frames
            frame_interval = max(1, int(total_frames / NUM_FRAMES_PER_VIDEO))
            print(f" => Target: {NUM_FRAMES_PER_VIDEO} frames (Interval: {frame_interval} frames)")

            current_frame = 0
            frames_processed = 0
            
            while current_frame < total_frames and frames_processed < NUM_FRAMES_PER_VIDEO:
                cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
                ret, frame = cap.read()
                if not ret:
                    break
                    
                start_ms = int((current_frame / fps) * 1000)
                
                # To be conservative, define a 2-second interval window for the ground truth
                end_ms = min(start_ms + 2000, int(duration_sec * 1000))
                
                print(f"\n -> [{video_id}] Extracting Frame {frames_processed+1}/{NUM_FRAMES_PER_VIDEO} at {start_ms/1000:.1f}s...")
                
                base64_img = encode_image_to_base64(frame)
                
                # 3. Gửi lên API
                print("    -> Sending to VLM for reasoning...")
                try:
                    response = client.chat.completions.create(
                        model=model_id,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": PROMPT},
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/jpeg;base64,{base64_img}"
                                        }
                                    }
                                ]
                            }
                        ],
                        max_tokens=2500, # Increased max_tokens since output is larger
                        temperature=0.7,
                    )
                    
                    content = response.choices[0].message.content
                    
                    # Cố gắng parse JSON, đề phòng VLM trả về markdown ```json ... ```
                    content = content.replace("```json", "").replace("```", "").strip()
                    data = json.loads(content)
                    
                    queries_list = data.get("queries", [])
                    if not isinstance(queries_list, list):
                        print("    [!] Error: 'queries' field is not a list.")
                        continue
                        
                    print(f"    [+] Generated {len(queries_list)} queries.")
                    
                    for idx, q in enumerate(queries_list):
                        category = q.get("query_category", "unknown")
                        q_text = q.get("synthetic_query", "")
                        
                        # Tạo Query ID bao gồm category để đảm bảo unique và dễ theo dõi
                        # Ví dụ: SYN_K01_V001_00500_ocr
                        query_id = f"{video_id}_{current_frame:05d}_{category}"
                        
                        # Mapping difficulty level slightly based on category (optional, using 2 as default)
                        difficulty = 2
                        if category in ["causal_reasoning", "temporal_frequency", "emotion_sentiment"]:
                            difficulty = 3
                        elif category in ["ocr", "attributes_object", "scene_description"]:
                            difficulty = 1
                            
                        record = {
                            "query_id": query_id,
                            "task": "textual_kis",
                            "query_category": category,
                            "difficulty_level": difficulty,
                            "query_text": q_text,
                            "reference_image": "",
                            "ground_truth": {
                                "acceptable_intervals": [
                                    {
                                        "video_id": video_id,
                                        "start_ms": start_ms,
                                        "end_ms": end_ms
                                    }
                                ]
                            },
                            "metadata": {
                                "vlm_caption": data.get("caption", ""),
                                "entities": data.get("entities", [])
                            }
                        }
                        
                        # Lưu vào file JSONL
                        f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        f_out.flush()
                        
                        # In ra 1 query ngẫu nhiên để quan sát (hoặc in tắt)
                        if idx == 0 or idx == len(queries_list) - 1:
                            print(f"      - [{category}] {q_text[:80]}...".encode('ascii', 'ignore').decode())
                    
                except json.JSONDecodeError:
                    print("    [!] Error: VLM did not return a valid JSON format.")
                    print(f"    [Raw Output]: {content.encode('ascii', 'ignore').decode()[:100]}...")
                except Exception as e:
                    print(f"    [!] API Request Error: {e}")
                
                # Nhảy tới interval tiếp theo
                current_frame += frame_interval
                frames_processed += 1
                
            cap.release()
            
    print(f"\n[3] Done! Data saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
