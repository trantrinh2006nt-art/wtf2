import os
import json
import random

GT_FILE = "dataset/queries/synthetic_queries.jsonl"
OUT_FILE = "dataset/queries/predictions_dummy.jsonl"

def main():
    if not os.path.exists(GT_FILE):
        print(f"Error: {GT_FILE} does not exist.")
        return
        
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    
    count = 0
    with open(GT_FILE, 'r', encoding='utf-8') as f_in, \
         open(OUT_FILE, 'w', encoding='utf-8') as f_out:
         
        for line in f_in:
            if not line.strip(): continue
            gt = json.loads(line)
            
            # Simulate a predicted interval
            predicted_intervals = []
            
            # Simulate some true positives, some false positives
            # Let's say our dummy model has ~60% accuracy overall
            is_true_positive = random.random() < 0.6
            
            gt_interval = gt["ground_truth"]["acceptable_intervals"][0]
            
            if is_true_positive:
                # Add a slightly jittered correct prediction
                predicted_intervals.append({
                    "video_id": gt_interval["video_id"],
                    "start_ms": gt_interval["start_ms"] - random.randint(0, 500),
                    "end_ms": gt_interval["end_ms"] + random.randint(0, 500),
                    "confidence": random.uniform(0.85, 0.99),
                    "modality_source": random.choice(["vision", "text", "audio"])
                })
            else:
                # Add a completely wrong prediction (Hard Negative)
                predicted_intervals.append({
                    "video_id": gt_interval["video_id"], # same video but wrong time
                    "start_ms": gt_interval["start_ms"] + 50000,
                    "end_ms": gt_interval["end_ms"] + 55000,
                    "confidence": random.uniform(0.75, 0.95),
                    "modality_source": random.choice(["vision", "text", "audio"])
                })
                
            # Add some random noise candidates to fill top 10
            for _ in range(9):
                predicted_intervals.append({
                    "video_id": f"K01_V{random.randint(2, 50):03d}",
                    "start_ms": random.randint(0, 100000),
                    "end_ms": random.randint(105000, 110000),
                    "confidence": random.uniform(0.1, 0.8),
                    "modality_source": random.choice(["vision", "text", "audio"])
                })
                
            predicted_intervals.sort(key=lambda x: x["confidence"], reverse=True)
            
            pred_record = {
                "query_id": gt["query_id"],
                "task": gt["task"],
                "predicted_intervals": predicted_intervals,
                "metadata": {
                    "latency_ms": random.randint(50, 400),
                    "stage_survivals": {
                        "stage_1_keyword": random.randint(100, 500),
                        "stage_2_clip": random.randint(20, 100),
                        "stage_3_vlm": 10
                    }
                }
            }
            
            f_out.write(json.dumps(pred_record, ensure_ascii=False) + "\n")
            count += 1
            
    print(f"Generated {count} dummy predictions. Saved to {OUT_FILE}")

if __name__ == "__main__":
    main()
