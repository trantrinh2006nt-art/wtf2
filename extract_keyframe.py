import os
import glob
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def extract_single_video(mp4_file, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out_pattern = os.path.join(out_dir, "%04d.jpg")
    
    cmd = [
        "ffmpeg", "-i", mp4_file,
        "-vf", "fps=1",
        "-q:v", "2",
        out_pattern,
        "-hide_banner", "-loglevel", "error", "-n"
    ]
    subprocess.run(cmd)
    # Trả về tên file để có thể xử lý log nếu cần ở luồng chính
    return os.path.basename(mp4_file)

def process_videos_parallel():
    input_root = "videos"
    output_root = "keyframes_1fps"
    
    # Gom tất cả các tác vụ thành một danh sách
    tasks = []
    
    video_folders = sorted(glob.glob(os.path.join(input_root, "Videos_*")))
    for folder_path in video_folders:
        folder_name = os.path.basename(folder_path)
        keyframe_folder_name = folder_name.replace("Videos_", "Keyframes_")
        mp4_files = sorted(glob.glob(os.path.join(folder_path, "*.mp4")))
        
        for mp4_file in mp4_files:
            video_name = os.path.splitext(os.path.basename(mp4_file))[0]
            out_dir = os.path.join(output_root, keyframe_folder_name, video_name)
            tasks.append((mp4_file, out_dir))
            
    print(f"Bắt đầu trích xuất {len(tasks)} videos song song...")
    
    # Chạy đa luồng (sử dụng 8 worker để tối ưu đa nhân của CPU)
    with ProcessPoolExecutor(max_workers=8) as executor:
        # Submit tất cả các tác vụ và lưu lại danh sách các Future
        futures = [executor.submit(extract_single_video, task[0], task[1]) for task in tasks]
        
        # Bọc danh sách future vào as_completed và tqdm để hiển thị thanh tiến trình
        # total=len(futures) giúp tqdm biết chính xác tổng số lượng để tính % và thời gian còn lại
        for future in tqdm(as_completed(futures), total=len(futures), desc="Đang trích xuất keyframes"):
            # Gọi future.result() nếu muốn lấy kết quả trả về từ hàm (ở đây là tên file) hoặc bắt lỗi
            try:
                video_name = future.result()
            except Exception as e:
                print(f"\nLỗi khi xử lý một video: {e}")

if __name__ == "__main__":
    process_videos_parallel()