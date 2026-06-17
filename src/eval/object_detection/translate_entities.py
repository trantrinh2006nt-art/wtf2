import json
import concurrent.futures
from pathlib import Path
from tqdm import tqdm
from deep_translator import GoogleTranslator

def translate_text(text):
    try:
        # Re-instantiate to avoid thread conflicts
        return text, GoogleTranslator(source='vi', target='en').translate(text)
    except Exception:
        return text, text

def main():
    queries_path = Path("/data/aic/shared/datasets/queries/queries.jsonl")
    cache_path = Path("/data/aic/projects/trinhnhan-aic/VER/src/eval/object_detection/translation_cache.json")
    
    print("1. Extracting unique entities...")
    unique_entities = set()
    with open(queries_path, "r") as f:
        for line in f:
            data = json.loads(line)
            entities = data.get("metadata", {}).get("entities", [])
            unique_entities.update(entities)
            
    entities_list = list(unique_entities)
    print(f"Found {len(entities_list)} unique entities.")
    
    translation_cache = {}
    if cache_path.exists():
        with open(cache_path, "r") as f:
            translation_cache = json.load(f)
            
    to_translate = [e for e in entities_list if e not in translation_cache]
    print(f"Need to translate {len(to_translate)} new entities...")
    
    if to_translate:
        print("2. Translating with 50 threads (Super Fast)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=50) as executor:
            results = list(tqdm(executor.map(translate_text, to_translate), total=len(to_translate)))
            
        for vi, en in results:
            translation_cache[vi] = en
            
        with open(cache_path, "w") as f:
            json.dump(translation_cache, f, ensure_ascii=False, indent=2)
            
    print("Done! Cache saved to translation_cache.json")

if __name__ == "__main__":
    main()
