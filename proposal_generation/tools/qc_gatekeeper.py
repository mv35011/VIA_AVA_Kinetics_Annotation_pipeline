import os
import sys
import json
import argparse
import shutil
import zipfile
import re
import math
import itertools
import random
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import cohen_kappa_score
from collections import defaultdict

# =============================================================================
# 1. EMBEDDED CONFIGURATION
# =============================================================================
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

WEIGHT_IOU = 0.60
WEIGHT_ATTR = 0.40
THRESH_PASS = 0.70
THRESH_DISCARD = 0.30


# =============================================================================
# 2. EMBEDDED UTILITIES
# =============================================================================

class Via3Json:
    def __init__(self, json_path, mode='dump'):
        self.json_path = json_path
        self.data = {
            "project": {
                "pid": "via3_project",
                "rev": "1",
                "rev_timestamp": 1600000000000,
                "pname": "VIA3 Project",
                "creator": "VIA",
                "created": 1600000000000,
                "vid_list": []
            },
            "config": {
                "file": {"loc_prefix": {"1": "", "2": "", "3": "", "4": ""}},
                "ui": {
                    "file_content_align": "center",
                    "file_metadata_editor_visible": True,
                    "file_metadata_editor_visible_on_startup": True,
                    "image_grid_content_align": "center",
                    "image_grid_page_size": 50,
                    "image_grid_show_image_tooltip": True,
                    "left_sidebar_visible": True,
                    "right_sidebar_visible": True
                }
            },
            "attribute": {}, "file": {}, "metadata": {}, "view": {}
        }

    def dumpPrejects(self, vid_list, pname="Task"):
        self.data['project']['vid_list'] = vid_list
        self.data['project']['pname'] = pname

    def dumpAttributes(self, attr_dict): self.data['attribute'] = attr_dict

    def dumpFiles(self, file_dict): self.data['file'] = file_dict

    def dumpMetedatas(self, meta_dict): self.data['metadata'] = meta_dict

    def dumpViews(self, view_dict): self.data['view'] = view_dict

    def dempJsonSave(self):
        with open(self.json_path, 'w') as f: json.dump(self.data, f)


class AssignmentGenerator:
    def generate_assignments(self, clip_ids, annotators, strategy='saturation'):
        assignments = defaultdict(list)
        if not annotators: return {}
        for i, clip in enumerate(clip_ids):
            user = annotators[i % len(annotators)]
            assignments[user].append(clip)
        return dict(assignments)


class WorkPackageBuilder:
    def __init__(self, source_dir, output_dir):
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _create_consolidated_via_project(self, task_name, clip_list, output_json_path):
        via3 = Via3Json(str(output_json_path), mode='dump')
        person_id_attr = {
            '9': dict(aname='person_id', type=1, options={'_': ''}, default_value='-1', anchor_id='FILE1_Z0_XY1')}
        combined_attrs = {**VIA_ATTRIBUTES, **person_id_attr}

        files_dict = {}
        metadatas_dict = {}
        file_id_counter = 1
        all_frames_map = defaultdict(list)

        for clip_id in clip_list:
            json_path = self.source_dir / f"{clip_id}.json"
            if not json_path.exists(): continue
            with open(json_path, 'r') as f:
                data = json.load(f)
                for det in data:
                    all_frames_map[det['frame']].append(det)

        def sort_key(fname):
            match = re.search(r'(.+)_frame_(\d+)', fname)
            if match: return (match.group(1), int(match.group(2)))
            return (fname, 0)

        sorted_filenames = sorted(all_frames_map.keys(), key=sort_key)

        for fname in sorted_filenames:
            fid_str = str(file_id_counter)
            clean_fname = os.path.basename(fname)

            # --- FINAL FIX FOR VIA LOCAL MODE ---
            # loc: 1 means "Local File (User will provide it)"
            # src: "" means "No pre-defined path"
            # fname: "clean_fname" means "Match against this name when user drops file"
            files_dict[fid_str] = {
                'fid': fid_str,
                'fname': clean_fname,
                'type': 2,
                'loc': 1,  # 1 = Local
                'src': ""  # Empty source prevents "File Not Found" errors
            }

            detections = all_frames_map[fname]
            for idx, d in enumerate(detections, 1):
                x1, y1, x2, y2 = d['bbox']
                w, h = x2 - x1, y2 - y1
                av_dict = {k: '' for k in VIA_ATTRIBUTES.keys()}
                av_dict['9'] = str(d['track_id'])
                mid = f"v{fid_str}_{idx}"
                metadatas_dict[mid] = {"vid": fid_str, "xy": [2, float(x1), float(y1), float(w), float(h)],
                                       "av": av_dict}
            file_id_counter += 1

        if not files_dict: return False, []

        vid_list = list(files_dict.keys())
        via3.dumpPrejects(vid_list, pname=task_name)
        via3.dumpAttributes(combined_attrs)
        via3.dumpFiles(files_dict)
        via3.dumpMetedatas(metadatas_dict)

        views_dict = {}
        for i, vid in enumerate(vid_list):
            views_dict[vid] = {
                "fid_list": [vid]
            }
        via3.dumpViews(views_dict)

        via3.dempJsonSave()
        return True, sorted_filenames

    def build_packages(self, annotators, batch_name, strategy='saturation', max_clips_per_zip=50):
        all_json_files = list(self.source_dir.glob("*.json"))
        clip_ids = [f.stem for f in all_json_files]
        if not clip_ids: return

        assigner = AssignmentGenerator()
        assignments = assigner.generate_assignments(clip_ids, annotators)

        for user, assigned_clips in tqdm(assignments.items(), desc="Building Packages"):
            total_clips = len(assigned_clips)
            num_chunks = math.ceil(total_clips / max_clips_per_zip)

            for chunk_idx in range(num_chunks):
                start = chunk_idx * max_clips_per_zip
                end = start + max_clips_per_zip
                chunk_clips = assigned_clips[start:end]

                part_suffix = f"_Part_{chunk_idx + 1}" if num_chunks > 1 else ""
                pkg_name = f"{batch_name}_{user}{part_suffix}"
                zip_path = self.output_dir / f"{pkg_name}.zip"
                temp_json_path = self.source_dir / f"{pkg_name}_project.json"

                success, image_list = self._create_consolidated_via_project(pkg_name, chunk_clips, temp_json_path)

                if success:
                    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                        zf.write(temp_json_path, arcname=f"{pkg_name}_via.json")
                        for img_name in image_list:
                            clean_name = os.path.basename(img_name)
                            img_path = self.source_dir / clean_name
                            if img_path.exists():
                                zf.write(img_path, arcname=clean_name)
                            else:
                                img_path = self.source_dir / img_name
                                if img_path.exists():
                                    zf.write(img_path, arcname=clean_name)
                    if temp_json_path.exists(): temp_json_path.unlink()


# =============================================================================
# 3. GATEKEEPER LOGIC
# =============================================================================

def calculate_iou(boxA, boxB):
    xA_min, yA_min = boxA[0], boxA[1]
    xA_max, yA_max = boxA[0] + boxA[2], boxA[1] + boxA[3]
    xB_min, yB_min = boxB[0], boxB[1]
    xB_max, yB_max = boxB[0] + boxB[2], boxB[1] + boxB[3]
    xi1, yi1 = max(xA_min, xB_min), max(yA_min, yB_min)
    xi2, yi2 = min(xA_max, xB_max), min(yA_max, yB_max)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    boxA_area, boxB_area = boxA[2] * boxA[3], boxB[2] * boxB[3]
    union_area = boxA_area + boxB_area - inter_area
    return inter_area / union_area if union_area > 0 else 0


class QCGatekeeper:
    def __init__(self, batch_root, received_dir):
        self.batch_root = Path(batch_root)
        self.received_dir = Path(received_dir)
        self.staging_dir = self.batch_root / "04_staging_data"
        self.golden_dir = self.batch_root / "08_golden_set"
        self.adjudication_dir = self.batch_root / "09_adjudication"
        self.reports_dir = self.batch_root / "07_qc_reports"

        for p in [self.golden_dir, self.adjudication_dir, self.reports_dir]:
            p.mkdir(parents=True, exist_ok=True)

        manifest_files = list((self.batch_root / "05_work_packages").glob("*_QC_Manifest.json"))
        if not manifest_files:
            print("❌ No QC Manifest found in 05_work_packages.")
            sys.exit(1)

        with open(manifest_files[0], 'r') as f:
            self.manifest = json.load(f)
        self.qc_map = self.manifest['qc_mapping']
        self.annotator_data = self._load_annotator_jsons()

    def _load_annotator_jsons(self):
        data_store = defaultdict(lambda: defaultdict(list))
        json_files = list(self.received_dir.glob("*.json"))
        print(f"📂 Loading {len(json_files)} annotator files...")

        for jf in json_files:
            user_id = None
            for known_user in self.manifest['user_assignments'].keys():
                if known_user in jf.name: user_id = known_user; break
            if not user_id: continue

            with open(jf, 'r') as f:
                raw = json.load(f)
            files_map, meta_map = raw.get('file', {}), raw.get('metadata', {})

            for fid, finfo in files_map.items():
                fname = finfo['fname']
                clip_id = os.path.basename(fname).split("_frame_")[0]
                boxes = [mdata for mdata in meta_map.values() if mdata['vid'] == fid]
                data_store[user_id][clip_id].extend(boxes)
        return data_store

    def calculate_clip_score(self, clip_id, user1, user2):
        data1 = self.annotator_data.get(user1, {}).get(clip_id, [])
        data2 = self.annotator_data.get(user2, {}).get(clip_id, [])
        if not data1 or not data2: return 0.0, 0.0, 0.0

        matched_pairs, ious = [], []
        for box1 in data1:
            best_iou, best_match = 0, None
            b1_shape = box1.get('xy', [])[1:]
            for box2 in data2:
                b2_shape = box2.get('xy', [])[1:]
                iou = calculate_iou(b1_shape, b2_shape)
                if iou > best_iou: best_iou, best_match = iou, box2
            if best_match and best_iou > 0.5:
                ious.append(best_iou)
                matched_pairs.append((box1, best_match))
            else:
                ious.append(0)

        kappa = 0
        if matched_pairs:
            flat_u1, flat_u2 = [], []
            for (b1, b2) in matched_pairs:
                for attr_id in VIA_ATTRIBUTES.keys():
                    flat_u1.append(str(b1['av'].get(attr_id, "")))
                    flat_u2.append(str(b2['av'].get(attr_id, "")))
            if flat_u1 == flat_u2:
                kappa = 1.0
            else:
                try:
                    k = cohen_kappa_score(flat_u1, flat_u2)
                    kappa = 0 if np.isnan(k) else k
                except:
                    kappa = 0

        avg_iou = np.mean(ious) if ious else 0
        final_score = (avg_iou * WEIGHT_IOU) + (max(0, kappa) * WEIGHT_ATTR)
        return round(final_score, 4), round(avg_iou, 4), round(kappa, 4)

    def run(self):
        report_data, adjudication_clips = [], []
        print("🚦 Starting Gatekeeper Analysis...")

        for clip_id, annotators in tqdm(self.qc_map.items()):
            userA, userB = annotators
            score, iou, kappa = self.calculate_clip_score(clip_id, userA, userB)

            status = "DISCARD"
            if score >= THRESH_PASS:
                status = "PASS"
            elif score > THRESH_DISCARD:
                status = "ADJUDICATE"

            report_data.append(
                {"clip_id": clip_id, "user_A": userA, "user_B": userB, "score": score, "iou": iou, "kappa": kappa,
                 "status": status})

            if status == "PASS":
                self._save_to_golden_set(clip_id, userA)
            elif status == "ADJUDICATE":
                draft_user = userA if iou > 0.5 else userB
                adjudication_clips.append((clip_id, draft_user))

        csv_path = self.reports_dir / "QC_Gatekeeper_Report.csv"
        pd.DataFrame(report_data).to_csv(csv_path, index=False)

        if adjudication_clips: self._create_adjudication_package_via_builder(adjudication_clips)

        print("\n🏆 GATEKEEPER RESULTS")
        print(f"   ✅ Pass:       {len([r for r in report_data if r['status'] == 'PASS'])}")
        print(f"   ⚠️ Adjudicate: {len([r for r in report_data if r['status'] == 'ADJUDICATE'])}")
        print(f"   ❌ Discard:    {len([r for r in report_data if r['status'] == 'DISCARD'])}")
        print(f"   📄 Report:     {csv_path}")

    def _convert_via_to_stags(self, clip_id, user_id):
        user_file = list(self.received_dir.glob(f"*{user_id}*.json"))[0]
        with open(user_file, 'r') as f:
            raw = json.load(f)

        stags_output = []
        target_fids = [k for k, v in raw['file'].items() if clip_id in v['fname']]

        for fid in target_fids:
            fname = raw['file'][fid]['fname']
            clean_fname = os.path.basename(fname)
            for mid, mdata in raw['metadata'].items():
                if mdata['vid'] == fid:
                    xy = mdata.get('xy', [])
                    if len(xy) < 5: continue
                    x, y, w, h = xy[1], xy[2], xy[3], xy[4]
                    bbox = [x, y, x + w, y + h]
                    tid = mdata.get('av', {}).get('9', -1)
                    entry = {"video_id": clip_id, "frame": clean_fname,
                             "track_id": int(tid) if str(tid).isdigit() else -1, "bbox": bbox}
                    stags_output.append(entry)

        return stags_output, [os.path.basename(raw['file'][f]['fname']) for f in target_fids]

    def _save_to_golden_set(self, clip_id, user_id):
        data, _ = self._convert_via_to_stags(clip_id, user_id)
        out_path = self.golden_dir / f"{clip_id}.json"
        with open(out_path, 'w') as f: json.dump(data, f, indent=2)

    def _create_adjudication_package_via_builder(self, clip_list):
        print(f"\n📦 Packaging {len(clip_list)} clips using WorkPackageBuilder...")
        temp_staging = self.adjudication_dir / "temp_staging"
        if temp_staging.exists(): shutil.rmtree(temp_staging)
        temp_staging.mkdir()

        images_needed = set()
        for clip_id, draft_user in clip_list:
            data, imgs = self._convert_via_to_stags(clip_id, draft_user)
            with open(temp_staging / f"{clip_id}.json", 'w') as f: json.dump(data, f)
            images_needed.update(imgs)

        print(f"   Copying {len(images_needed)} images to staging...")
        for img in images_needed:
            src = self.staging_dir / img
            dst = temp_staging / img
            if src.exists():
                shutil.copy2(src, dst)
            else:
                print(f"⚠️ Missing: {img}")

        print("   🚀 Running WorkPackageBuilder...")
        builder = WorkPackageBuilder(source_dir=temp_staging, output_dir=self.adjudication_dir)
        builder.build_packages(annotators=["Master"], batch_name="Adjudication_Task", strategy="saturation",
                               max_clips_per_zip=1000)

        shutil.rmtree(temp_staging)
        print("✅ Adjudication Package Generation Complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_root", required=True)
    parser.add_argument("--received_dir", required=True)
    args = parser.parse_args()

    gatekeeper = QCGatekeeper(args.batch_root, args.received_dir)
    gatekeeper.run()