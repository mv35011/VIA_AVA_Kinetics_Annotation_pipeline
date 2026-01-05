import json
import cv2
import numpy as np
import os
import sys
from pathlib import Path
from dataclasses import dataclass

# 1. SETUP PATHS
# This ensures we can import 'rfdetr' from the root folder
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

# 2. IMPORTS
from rfdetr import RFDETRMedium  # In ROOT
from proposal_generation.tools.byte_tracker import BYTETracker  # In TOOLS (Fixed Import)
from proposal_generation.tools.stags_selector import KeyframeSelector  # In TOOLS (Fixed Import)


@dataclass
class TrackerArgs:
    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8
    mot20: bool = False


class STAGSExtractor:
    def __init__(self, device='cuda', delta_seconds=2.0):
        self.device = device
        self.delta_seconds = delta_seconds

        # Initialize Models
        self.detector = RFDETRMedium(device=self.device)
        self.selector = KeyframeSelector(self.detector, self.device, person_class_id=1)
        self.tracker_args = TrackerArgs()

    def process_clip(self, video_path, output_img_dir):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        delta_frames = int(self.delta_seconds * fps)

        # 1. Select Anchor
        anchor_idx = self.selector.select_best_keyframe_index(video_path)

        if anchor_idx is None:
            cap.release()
            return None

        # 2. Define Window
        pre_idx = max(0, anchor_idx - delta_frames)
        post_idx = min(total_frames - 1, anchor_idx + delta_frames)

        target_indices = {
            pre_idx: "pre",
            anchor_idx: "anchor",
            post_idx: "post"
        }

        # 3. Track
        tracker = BYTETracker(self.tracker_args, frame_rate=fps)
        results_data = []

        cap.set(cv2.CAP_PROP_POS_FRAMES, pre_idx)
        current_idx = pre_idx

        while current_idx <= post_idx:
            ret, frame = cap.read()
            if not ret: break

            dets = self.detector.predict(frame, threshold=0.4)

            tracker_inputs = []
            if hasattr(dets, 'class_id') and len(dets.class_id) > 0:
                mask = (dets.class_id == 1)
                if mask.any():
                    bboxes = dets.xyxy[mask]
                    scores = dets.confidence[mask]
                    tracker_inputs = np.column_stack((bboxes, scores))

            img_info = (frame.shape[0], frame.shape[1])

            if len(tracker_inputs) > 0:
                online_targets = tracker.update(tracker_inputs, img_info, img_info)
            else:
                online_targets = tracker.update(np.empty((0, 5)), img_info, img_info)

            if current_idx in target_indices:
                clip_stem = Path(video_path).stem
                fname = f"{clip_stem}_frame_{current_idx:04d}.jpg"
                save_path = os.path.join(output_img_dir, fname)

                cv2.imwrite(save_path, frame)

                for t in online_targets:
                    x1, y1, w, h = t.tlwh
                    frame_dets = {
                        "video_id": clip_stem,
                        "frame": fname,
                        "track_id": int(t.track_id),
                        "bbox": [float(x1), float(y1), float(x1 + w), float(y1 + h)],
                        "role": target_indices[current_idx]
                    }
                    results_data.append(frame_dets)

            current_idx += 1

        cap.release()
        return results_data