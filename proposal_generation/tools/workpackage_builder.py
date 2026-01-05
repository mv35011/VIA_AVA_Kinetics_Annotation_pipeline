import os
import json
import argparse
import zipfile
import re
import math
import sys
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

# -----------------------------------------------------------------------------
# PATH SETUP & IMPORTS
# -----------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

# Import Central Config (The Source of Truth)
try:
    from config.config import VIA_ATTRIBUTES
    from proposal_generation.tools.assignment_generator import AssignmentGenerator
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("   Ensure 'tools/config.py' and 'tools/assignment_generator.py' exist.")
    sys.exit(1)

# Import VIA Tool (Fallback logic)
try:
    from proposal_generation.tools.via3_tool import Via3Json
except ImportError:
    try:
        sys.path.append(root_dir)
        from via3_tool import Via3Json
    except ImportError:
        print("❌ Critical Error: via3_tool.py not found.")
        sys.exit(1)


# -----------------------------------------------------------------------------
# BUILDER CLASS
# -----------------------------------------------------------------------------
class WorkPackageBuilder:
    def __init__(self, source_dir, output_dir):
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _create_consolidated_via_project(self, task_name, clip_list, output_json_path):
        """
        Merges annotations from 50+ clips into a single VIA Project JSON.
        """
        via3 = Via3Json(str(output_json_path), mode='dump')

        # 1. Add Person ID Attribute (Layer 9 - Dynamic)
        # We append this to the static 8-layer taxonomy
        person_id_attr = {
            '9': dict(aname='person_id', type=1, options={'_': ''}, default_value='-1', anchor_id='FILE1_Z0_XY1')}
        combined_attrs = {**VIA_ATTRIBUTES, **person_id_attr}

        files_dict = {}
        metadatas_dict = {}
        file_id_counter = 1

        # 2. Aggregate Data
        all_frames_map = defaultdict(list)

        for clip_id in clip_list:
            json_path = self.source_dir / f"{clip_id}.json"
            if not json_path.exists(): continue

            with open(json_path, 'r') as f:
                data = json.load(f)
                for det in data:
                    all_frames_map[det['frame']].append(det)

        # 3. Sort Keys (Clip Name -> Frame Number)
        def sort_key(fname):
            match = re.search(r'(.+)_frame_(\d+)', fname)
            if match:
                return (match.group(1), int(match.group(2)))
            return (fname, 0)

        sorted_filenames = sorted(all_frames_map.keys(), key=sort_key)

        # 4. Build VIA Structure
        for fname in sorted_filenames:
            fid_str = str(file_id_counter)

            # FILE ENTRY
            files_dict[fid_str] = {'fname': fname, 'type': 2, 'loc': 1}

            # REGION ENTRIES
            detections = all_frames_map[fname]
            for idx, d in enumerate(detections, 1):
                x1, y1, x2, y2 = d['bbox']
                w = x2 - x1
                h = y2 - y1

                # Default Attributes (Empty strings for actions, Pre-filled Person ID)
                av_dict = {k: '' for k in VIA_ATTRIBUTES.keys()}
                av_dict['9'] = str(d['track_id'])

                mid = f"v{fid_str}_{idx}"
                metadatas_dict[mid] = {
                    "vid": fid_str,
                    "xy": [2, float(x1), float(y1), float(w), float(h)],
                    "av": av_dict
                }
            file_id_counter += 1

        if not files_dict: return False, []

        # 5. Dump to JSON
        vid_list = list(files_dict.keys())
        via3.dumpPrejects(vid_list, pname=task_name)
        via3.dumpConfigs()
        via3.dumpAttributes(combined_attrs)
        via3.dumpFiles(files_dict)
        via3.dumpMetedatas(metadatas_dict)

        # Views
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
            print("❌ No JSON data found in staging directory.")
            return

        print(f"📦 Packaging {len(clip_ids)} clips for {len(annotators)} annotators...")

        # 2. Assign Tasks
        assigner = AssignmentGenerator()
        if strategy == 'pairwise':
            assignments = assigner.generate_pairwise_assignments(clip_ids, annotators)
        else:
            assignments = assigner.generate_assignments(clip_ids, annotators, strategy='saturation')

        # 3. Create Zips (Chunked)
        for user, assigned_clips in tqdm(assignments.items(), desc="Building Packages"):

            # Chunking Logic (e.g., 200 clips -> 4 zips of 50)
            total_clips = len(assigned_clips)
            num_chunks = math.ceil(total_clips / max_clips_per_zip)

            for chunk_idx in range(num_chunks):
                start = chunk_idx * max_clips_per_zip
                end = start + max_clips_per_zip
                chunk_clips = assigned_clips[start:end]

                # Naming
                part_suffix = f"_Part_{chunk_idx + 1}" if num_chunks > 1 else ""
                pkg_name = f"{batch_name}_{user}{part_suffix}"
                zip_path = self.output_dir / f"{pkg_name}.zip"

                # Create Consolidated VIA Project
                temp_json_path = self.source_dir / f"{pkg_name}_project.json"
                success, image_list = self._create_consolidated_via_project(pkg_name, chunk_clips, temp_json_path)

                if success:
                    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                        # Write Project File (Renamed to match package)
                        zf.write(temp_json_path, arcname=f"{pkg_name}_via.json")

                        # Write Images (Flat at root)
                        for img_name in image_list:
                            img_path = self.source_dir / img_name
                            if img_path.exists():
                                zf.write(img_path, arcname=img_name)

                    # Cleanup
                    if temp_json_path.exists(): temp_json_path.unlink()

        # 4. Save Master Manifest (Critical for QC)
        qc_map = defaultdict(list)
        for user, clips in assignments.items():
            for c in clips: qc_map[c].append(user)

        manifest = {
            "batch_name": batch_name,
            "qc_mapping": dict(qc_map),
            "user_assignments": dict(assignments)
        }

        with open(self.output_dir / f"{batch_name}_QC_Manifest.json", 'w') as f:
            json.dump(manifest, f, indent=2)

        print(f"✅ Packages built in: {self.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--annotators", required=True)
    parser.add_argument("--batch_name", default="batch01")
    parser.add_argument("--strategy", default="pairwise")
    parser.add_argument("--chunk_size", type=int, default=50)
    args = parser.parse_args()

    annotator_list = [a.strip() for a in args.annotators.split(',')]
    builder = WorkPackageBuilder(args.source_dir, args.output_dir)
    builder.build_packages(annotator_list, args.batch_name, args.strategy, args.chunk_size)