import os
import json
import argparse
import zipfile
import re
import math
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

# Import local tools
from proposal_generation.tools.assignment_generator import AssignmentGenerator

try:
    from proposal_generation.tools.via3_tool import Via3Json
except ImportError:
    # Fallback import
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from via3_tool import Via3Json

# --- YOUR 8-LAYER TAXONOMY ---
VIA_ATTRIBUTES = {
    '1': dict(aname='walking_behavior', type=2,
              options={'0': 'normal_walk', '1': 'fast_walk', '2': 'slow_walk', '3': 'standing_still', '4': 'jogging',
                       '5': 'window_shopping'}, default_option_id="", anchor_id='FILE1_Z0_XY1'),
    '2': dict(aname='phone_usage', type=2,
              options={'0': 'no_phone', '1': 'talking_phone', '2': 'texting', '3': 'taking_photo',
                       '4': 'listening_music'}, default_option_id="", anchor_id='FILE1_Z0_XY1'),
    '3': dict(aname='social_interaction', type=2,
              options={'0': 'alone', '1': 'talking_companion', '2': 'group_walking', '3': 'greeting_someone',
                       '4': 'asking_directions', '5': 'avoiding_crowd'}, default_option_id="",
              anchor_id='FILE1_Z0_XY1'),
    '4': dict(aname='carrying_items', type=2,
              options={'0': 'empty_hands', '1': 'shopping_bags', '2': 'backpack', '3': 'briefcase_bag', '4': 'umbrella',
                       '5': 'food_drink', '6': 'multiple_items'}, default_option_id="", anchor_id='FILE1_Z0_XY1'),
    '5': dict(aname='street_behavior', type=2,
              options={'0': 'sidewalk_walking', '1': 'crossing_street', '2': 'waiting_signal', '3': 'looking_around',
                       '4': 'checking_map', '5': 'entering_building', '6': 'exiting_building'}, default_option_id="",
              anchor_id='FILE1_Z0_XY1'),
    '6': dict(aname='posture_gesture', type=2,
              options={'0': 'upright_normal', '1': 'looking_down', '2': 'looking_up', '3': 'hands_in_pockets',
                       '4': 'arms_crossed', '5': 'pointing_gesture', '6': 'bowing_gesture'}, default_option_id="",
              anchor_id='FILE1_Z0_XY1'),
    '7': dict(aname='clothing_style', type=2,
              options={'0': 'business_attire', '1': 'casual_wear', '2': 'tourist_style', '3': 'school_uniform',
                       '4': 'sports_wear', '5': 'traditional_wear'}, default_option_id="", anchor_id='FILE1_Z0_XY1'),
    '8': dict(aname='time_context', type=2,
              options={'0': 'rush_hour', '1': 'leisure_time', '2': 'shopping_time', '3': 'tourist_hours',
                       '4': 'lunch_break', '5': 'evening_stroll'}, default_option_id="", anchor_id='FILE1_Z0_XY1')
}


class WorkPackageBuilder:
    def __init__(self, source_dir, output_dir):
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _create_consolidated_via_project(self, task_name, clip_list, output_json_path):
        """
        Creates ONE single VIA JSON containing all frames/tracks for the provided list of clips.
        """
        via3 = Via3Json(str(output_json_path), mode='dump')

        # Add Person ID attribute
        person_id_attr = {
            '9': dict(aname='person_id', type=1, options={'_': ''}, default_value='-1', anchor_id='FILE1_Z0_XY1')}
        combined_attrs = {**VIA_ATTRIBUTES, **person_id_attr}

        files_dict = {}
        metadatas_dict = {}
        file_id_counter = 1

        # 1. Aggregate Data from all Clips
        all_frames_map = defaultdict(list)

        for clip_id in clip_list:
            json_path = self.source_dir / f"{clip_id}.json"
            if not json_path.exists(): continue

            with open(json_path, 'r') as f:
                data = json.load(f)
                for det in data:
                    all_frames_map[det['frame']].append(det)

        # 2. Sort frames (Group by Clip -> Pre/Anchor/Post)
        # Sort key: Clip Name + Frame Index (regex to extract number)
        def sort_key(fname):
            match = re.search(r'(.+)_frame_(\d+)', fname)
            if match:
                return (match.group(1), int(match.group(2)))
            return (fname, 0)

        sorted_filenames = sorted(all_frames_map.keys(), key=sort_key)

        # 3. Build VIA Structure
        for fname in sorted_filenames:
            fid_str = str(file_id_counter)
            # Add File
            files_dict[fid_str] = {'fname': fname, 'type': 2, 'loc': 1}

            # Add Regions (Boxes)
            detections = all_frames_map[fname]
            for idx, d in enumerate(detections, 1):
                x1, y1, x2, y2 = d['bbox']
                # Create attribute dict with defaults
                av_dict = {k: '' for k in VIA_ATTRIBUTES.keys()}
                av_dict['9'] = str(d['track_id'])  # Pre-fill Track ID

                mid = f"v{fid_str}_{idx}"
                metadatas_dict[mid] = {
                    "vid": fid_str,
                    "xy": [2, float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "av": av_dict
                }
            file_id_counter += 1

        if not files_dict: return False

        # 4. Dump Project
        vid_list = list(files_dict.keys())
        via3.dumpPrejects(vid_list, pname=task_name)
        via3.dumpConfigs()
        via3.dumpAttributes(combined_attrs)
        via3.dumpFiles(files_dict)
        via3.dumpMetedatas(metadatas_dict)

        # Add Views (1 Frame = 1 View)
        views_dict = {}
        for i, vid in enumerate(vid_list):
            views_dict[vid] = defaultdict(list)
            views_dict[vid]['fid_list'].append(str(i + 1))
        via3.dumpViews(views_dict)

        via3.dempJsonSave()
        return True, sorted_filenames

    def build_packages(self, annotators, batch_name, strategy='pairwise', max_clips_per_zip=50):
        # 1. Scan Source
        all_json_files = list(self.source_dir.glob("*.json"))
        clip_ids = [f.stem for f in all_json_files]
        if not clip_ids:
            print("❌ No data found to package.")
            return

        # 2. Assign
        assigner = AssignmentGenerator()
        if strategy == 'pairwise':
            assignments = assigner.generate_pairwise_assignments(clip_ids, annotators)
        else:
            assignments = assigner.generate_assignments(clip_ids, annotators, strategy='saturation')

        # QC Mapping (Reverse Lookup for later)
        qc_map = defaultdict(list)
        for user, clips in assignments.items():
            for c in clips: qc_map[c].append(user)

        # 3. Build Consolidated Zips (Chunked)
        print(f"\n📦 Building Zips (Chunk size: {max_clips_per_zip} clips/package)...")

        for user, assigned_clips in tqdm(assignments.items(), desc="Processing Annotators"):
            # Chunking Logic: Split list into chunks of 50
            total_clips = len(assigned_clips)
            num_chunks = math.ceil(total_clips / max_clips_per_zip)

            for chunk_idx in range(num_chunks):
                start = chunk_idx * max_clips_per_zip
                end = start + max_clips_per_zip
                chunk_clips = assigned_clips[start:end]

                # Naming: Batch_Safety_Annotator_A_Part_1.zip
                part_suffix = f"_Part_{chunk_idx + 1}" if num_chunks > 1 else ""
                pkg_name = f"{batch_name}_{user}{part_suffix}"
                zip_path = self.output_dir / f"{pkg_name}.zip"

                # A. Generate Consolidated JSON
                temp_json_path = self.source_dir / f"{pkg_name}_project.json"
                success, image_list = self._create_consolidated_via_project(pkg_name, chunk_clips, temp_json_path)

                if success:
                    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                        # Add Project File
                        zf.write(temp_json_path, arcname=f"{pkg_name}_via.json")

                        # Add Images (Flat structure or Folder?)
                        # Flat structure is easier for VIA relative paths
                        for img_name in image_list:
                            img_path = self.source_dir / img_name
                            if img_path.exists():
                                zf.write(img_path, arcname=img_name)
                            else:
                                print(f"⚠️ Missing: {img_name}")

                    # Clean temp JSON
                    temp_json_path.unlink()

        # 4. Save QC Manifest
        manifest = {
            "batch_name": batch_name,
            "qc_mapping": dict(qc_map),
            "user_assignments": dict(assignments)
        }
        with open(self.output_dir / f"{batch_name}_QC_Manifest.json", 'w') as f:
            json.dump(manifest, f, indent=2)

        print(f"\n✅ Packages ready in {self.output_dir}")
        print(f"📜 Manifest saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--annotators", required=True)
    parser.add_argument("--batch_name", default="batch01")
    parser.add_argument("--strategy", default="pairwise")
    parser.add_argument("--chunk_size", type=int, default=50)  # New Argument
    args = parser.parse_args()

    annotator_list = [a.strip() for a in args.annotators.split(',')]
    builder = WorkPackageBuilder(args.source_dir, args.output_dir)
    builder.build_packages(annotator_list, args.batch_name, args.strategy, args.chunk_size)