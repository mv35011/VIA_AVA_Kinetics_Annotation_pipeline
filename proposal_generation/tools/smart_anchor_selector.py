import argparse
import cv2
import numpy as np
import torch
import sys
import os

# Add project root to path so we can import rfdetr
sys.path.append(os.getcwd())

from rfdetr_engine import RFDETRMedium  # Assuming this is your model wrapper


class SmartAnchorSelector:
    def __init__(self, model_device='cuda', person_class_id=1):
        self.device = model_device
        self.person_class_id = person_class_id
        # Initialize RF-DETR once
        print(f"Loading RF-DETR on {self.device}...")
        self.model = RFDETRMedium(device=self.device)

    def _z_normalize(self, scores):
        """Standardize scores to have mean 0 and unit variance."""
        scores_arr = np.array(scores)
        std = np.std(scores_arr)
        if std < 1e-6:
            return np.zeros_like(scores_arr)
        return (scores_arr - np.mean(scores_arr)) / std

    def select_anchor(self, video_path, center_window_sec=4.0, stride=3):
        """
        Scans the center of the video to find the frame with:
        High Person Confidence (Clear visibility) + High Optical Flow (Peak Action).
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open {video_path}")
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0: fps = 30  # Fallback

        # Define Search Window (Center 4 seconds)
        mid_point = total_frames // 2
        window_radius = int((center_window_sec / 2) * fps)

        start_idx = max(0, mid_point - window_radius)
        end_idx = min(total_frames, mid_point + window_radius)

        # Create candidate indices (using stride for speed)
        candidate_indices = range(start_idx, end_idx, stride)

        print(f"Scanning {len(candidate_indices)} frames in search window [{start_idx}-{end_idx}]...")

        scores_conf = []
        scores_motion = []
        indices_processed = []

        prev_gray = None

        # We need to seek to the start first
        # Note: Seeking in loops is slow, better to read sequentially and skip
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        current_frame_pos = start_idx

        for target_idx in candidate_indices:
            # Skip frames until we reach target (faster than set(POS_FRAMES))
            while current_frame_pos < target_idx:
                cap.read()
                current_frame_pos += 1

            ret, frame = cap.read()
            current_frame_pos += 1
            if not ret: break

            # 1. Spatial Score (RF-DETR)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detections = self.model.predict(frame_rgb, threshold=0.4)

            conf_sum = 0.0
            if hasattr(detections, 'class_id') and detections.class_id is not None:
                # Filter for Person class only
                mask = (detections.class_id == self.person_class_id)
                if mask.any():
                    # Sum of confidences (rewards multiple people or very clear single person)
                    conf_sum = detections.confidence[mask].sum().item()

            # 2. Temporal Score (Optical Flow)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_mag = 0.0

            if prev_gray is not None:
                # Fast Optical Flow (Farneback)
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                motion_mag = mag.mean()

            scores_conf.append(conf_sum)
            scores_motion.append(motion_mag)
            indices_processed.append(target_idx)

            prev_gray = gray

        cap.release()

        if not indices_processed:
            return None

        # Normalize and Fuse Scores
        # Formula: 70% Motion (Action), 30% Visibility (Clarity)
        norm_motion = self._z_normalize(scores_motion)
        norm_conf = self._z_normalize(scores_conf)

        # Bias towards center (Tie-breaker)
        center_bias = 1.0 - (np.abs(np.array(indices_processed) - mid_point) / total_frames)

        final_scores = (0.7 * norm_motion) + (0.3 * norm_conf) + (0.1 * center_bias)

        best_idx_loc = np.argmax(final_scores)
        best_frame_idx = indices_processed[best_idx_loc]

        print(f"Selected Frame: {best_frame_idx} (Score: {final_scores[best_idx_loc]:.4f})")
        return best_frame_idx


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select the best Anchor Frame from a video clip.")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--window", type=float, default=4.0, help="Search window size in seconds (center focused)")
    parser.add_argument("--stride", type=int, default=3, help="Frame stride for scanning (higher = faster)")

    args = parser.parse_args()

    selector = SmartAnchorSelector()
    anchor_idx = selector.select_anchor(args.video, args.window, args.stride)

    if anchor_idx:
        print(f"ANCHOR_FOUND: {anchor_idx}")
    else:
        print("ANCHOR_FOUND: None")