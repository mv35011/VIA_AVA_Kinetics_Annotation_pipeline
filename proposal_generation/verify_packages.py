import argparse
import zipfile
import json
import cv2
import numpy as np
import os
import random
from pathlib import Path


def draw_boxes(image_bytes, metadata, filename):
    # Decode image from memory
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return None

    h, w, _ = img.shape

    # Metadata is the dict for this specific file from VIA JSON
    # Structure: metadata['xy'] = [2, x, y, w, h]
    # Structure: metadata['av'] = {'9': 'track_id', ...}

    # Loop through all regions (boxes) in this image
    for region in metadata:
        # 1. Get Coordinates
        shape = region.get('xy', [])
        if len(shape) < 5: continue

        # VIA Format: [shape_id, x, y, w, h]
        x, y, bw, bh = shape[1], shape[2], shape[3], shape[4]

        # 2. Get Track ID
        # We look for attribute '9' (person_id) as defined in your pipeline
        av = region.get('av', {})
        track_id = av.get('9', '??')

        # 3. Draw
        # Color: Green for box
        cv2.rectangle(img, (int(x), int(y)), (int(x + bw), int(y + bh)), (0, 255, 0), 2)

        # Text: Red background, White text for visibility
        label = f"ID: {track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

        cv2.rectangle(img, (int(x), int(y) - 20), (int(x) + tw, int(y)), (0, 0, 255), -1)
        cv2.putText(img, label, (int(x), int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return img


def verify_packages(packages_dir, output_dir, num_samples=3):
    packages_path = Path(packages_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    zips = list(packages_path.glob("*.zip"))

    if not zips:
        print(f"❌ No ZIP files found in {packages_dir}")
        return

    print(f"🔍 Inspecting {len(zips)} packages...")

    for zip_file in zips:
        package_name = zip_file.stem
        print(f"   > Checking {package_name}...")

        # Create folder for this package's debug images
        pkg_out_dir = out_path / package_name
        pkg_out_dir.mkdir(exist_ok=True)

        with zipfile.ZipFile(zip_file, 'r') as zf:
            # 1. Find the VIA Project JSON
            json_files = [f for f in zf.namelist() if f.endswith('.json')]
            if not json_files:
                print(f"     ⚠️ No JSON found in {zip_file.name}")
                continue

            # Assuming one project file per clip logic inside user zip
            # But user zip has multiple clips. Let's process the first JSON found or all?
            # Your zip structure: clip_id/clip_id_via.json

            # Let's verify 1 Clip per package to keep it fast, or all?
            # Let's do random sample of 1 clip from the zip

            # Group files by folder (Clip ID)
            clips_found = set()
            for f in json_files:
                # clip_001/clip_001_via.json -> clip_001
                clips_found.add(os.path.dirname(f))

            if not clips_found:
                print("     ⚠️ Structure seems wrong (no folders?)")
                continue

            # Pick one random clip to audit
            target_clip = random.choice(list(clips_found))
            target_json = f"{target_clip}/{target_clip}_via.json"

            print(f"     - Auditing clip: {target_clip}")

            try:
                with zf.open(target_json) as f:
                    project_data = json.load(f)
            except KeyError:
                print(f"     ❌ Could not open {target_json}")
                continue

            # 2. Parse VIA Data
            # VIA 3 structure: project_data['metadata'] contains all annotations
            # Metadata keys look like "v1_1", "v1_2" where v1 is file ID
            # Files are in project_data['file']

            files_store = project_data.get('file', {})
            metadata_store = project_data.get('metadata', {})

            # Create a map: FileID -> List of Metadata (Boxes)
            file_meta_map = {}
            for mid, mdata in metadata_store.items():
                vid = mdata.get('vid')  # This corresponds to file ID
                if vid not in file_meta_map: file_meta_map[vid] = []
                file_meta_map[vid].append(mdata)

            # 3. Extract and Draw
            # Get up to 'num_samples' images from this clip
            fids = list(files_store.keys())[:num_samples]

            for fid in fids:
                file_info = files_store[fid]
                fname = file_info['fname']  # e.g. clip_001_frame_0150.jpg

                # Full path in zip
                zip_img_path = f"{target_clip}/{fname}"

                try:
                    img_data = zf.read(zip_img_path)
                    meta_list = file_meta_map.get(fid, [])

                    annotated_img = draw_boxes(img_data, meta_list, fname)

                    if annotated_img is not None:
                        save_p = pkg_out_dir / f"DEBUG_{fname}"
                        cv2.imwrite(str(save_p), annotated_img)

                except KeyError:
                    print(f"     ❌ Missing image in zip: {zip_img_path}")

    print(f"\n✅ Verification complete. Check images in: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--packages_dir", required=True, help="Folder containing the generated ZIP files")
    parser.add_argument("--output_dir", default="verification_results", help="Where to save debug images")
    args = parser.parse_args()

    verify_packages(args.packages_dir, args.output_dir)