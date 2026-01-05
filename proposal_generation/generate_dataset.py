import os
import sys
import json
import csv
import argparse
import re
import cv2
from tqdm import tqdm
from pathlib import Path

# -----------------------------------------------------------------------------
# PATH SETUP & IMPORTS
# -----------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

try:
    from tools.config.config import VIA_ATTRIBUTES
except ImportError:
    print("❌ Critical Error: 'tools/config.py' not found.")
    sys.exit(1)


# -----------------------------------------------------------------------------
# LOGIC
# -----------------------------------------------------------------------------
def build_deterministic_mapping():
    """
    Creates a flattened ID map (1..N) based on the Config.
    """
    mapping = {}
    current_id = 1

    # Sort by Key (1, 2, 3...) from Config
    sorted_layers = sorted(VIA_ATTRIBUTES.items(), key=lambda x: int(x[0]))

    print("\n🗺️  Label Mapping (Action ID):")
    for attr_key, info in sorted_layers:
        print(f"   Layer {attr_key} [{info['aname']}]: Starts at {current_id}")
        mapping[attr_key] = current_id
        current_id += len(info['options'])

    print(f"   ✅ Total Classes: {current_id - 1}\n")
    return mapping


def process_via_file(json_path, frame_root_dir, action_base_map, fps):
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            project = json.load(f)
    except Exception as e:
        print(f"⚠️ Corrupted JSON {json_path}: {e}")
        return []

    # Map File ID -> Filename
    fid_to_fname = {k: v['fname'] for k, v in project.get('file', {}).items()}
    metadata = project.get('metadata', {})
    dims_cache = {}
    csv_rows = []

    for meta_id, meta_data in metadata.items():
        # 1. Resolve Filename
        fid = meta_data.get('vid')
        if fid not in fid_to_fname: continue
        filename = fid_to_fname[fid]

        # Regex to parse VideoID and FrameIndex
        match = re.match(r'(.+)_frame_(\d+)\.jpg', filename)
        if not match: continue

        video_id = match.group(1)
        frame_idx = int(match.group(2))
        timestamp = round(frame_idx / fps, 4)

        # 2. Get Dimensions (Lazy Load)
        if filename not in dims_cache:
            # Check likely paths
            candidates = [Path(frame_root_dir) / filename, Path(frame_root_dir) / video_id / filename]
            h, w = 720, 1280
            for p in candidates:
                if p.exists():
                    img = cv2.imread(str(p))
                    if img is not None:
                        h, w = img.shape[:2]
                        break
            dims_cache[filename] = (h, w)

        img_h, img_w = dims_cache[filename]

        # 3. Normalize Bounding Box
        xy = meta_data.get('xy', [])
        if len(xy) < 5: continue
        abs_x, abs_y, abs_w, abs_h = xy[1], xy[2], xy[3], xy[4]

        x1 = min(max(0.0, abs_x / img_w), 1.0)
        y1 = min(max(0.0, abs_y / img_h), 1.0)
        x2 = min(max(0.0, (abs_x + abs_w) / img_w), 1.0)
        y2 = min(max(0.0, (abs_y + abs_h) / img_h), 1.0)

        # 4. Extract Labels
        av = meta_data.get('av', {})
        person_id = av.get('9', '-1')

        # Check all layers defined in config
        for layer_key, base_id in action_base_map.items():
            option_val = av.get(layer_key, "")
            if option_val and option_val.strip() != "":
                try:
                    # Final ID = Base + Option Index
                    final_action_id = base_id + int(option_val)

                    csv_rows.append([
                        video_id, timestamp,
                        f"{x1:.4f}", f"{y1:.4f}", f"{x2:.4f}", f"{y2:.4f}",
                        final_action_id, person_id
                    ])
                except ValueError:
                    continue

    return csv_rows


def main():
    parser = argparse.ArgumentParser(description="Convert VIA JSONs to AVA CSV format.")
    parser.add_argument('--input_dir', required=True, help="Folder containing annotations and images")
    parser.add_argument('--output_csv', default='dataset.csv', help="Output CSV path")
    parser.add_argument('--fps', type=int, default=30, help="Video FPS")
    args = parser.parse_args()

    action_map = build_deterministic_mapping()

    # Find all JSONs (exclude manifests)
    input_path = Path(args.input_dir)
    json_files = [f for f in input_path.glob("*.json") if "manifest" not in f.name.lower()]

    if not json_files:
        print("❌ No annotation files found.")
        return

    print(f"📂 Processing {len(json_files)} files...")
    all_data = []

    for jf in tqdm(json_files):
        rows = process_via_file(jf, args.input_dir, action_map, args.fps)
        all_data.extend(rows)

    # Sort: Video -> Time -> Person
    all_data.sort(key=lambda x: (x[0], float(x[1]), int(x[7]) if str(x[7]).isdigit() else -1))

    # Write CSV
    header = ['video_id', 'timestamp', 'x1', 'y1', 'x2', 'y2', 'action_id', 'person_id']
    with open(args.output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(all_data)

    print(f"🎉 Saved {len(all_data)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()