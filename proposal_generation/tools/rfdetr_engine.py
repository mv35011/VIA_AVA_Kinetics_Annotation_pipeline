import torch
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional, List

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# Adjust this import to match your local library structure.
# Example: If your library is in a folder named 'rfdetr', this should work.
try:
    from rfdetr import build_rfdetr, RFDETRBase
except ImportError:
    # Fallback/Placeholder if specific class not found, strictly for debugging
    print("⚠️ Warning: Could not import 'rfdetr' library directly. Assuming manual path setup.")
    # You might need to add: sys.path.append('/path/to/rfdetr_repo')


@dataclass
class Detections:
    xyxy: np.ndarray  # [x1, y1, x2, y2]
    confidence: np.ndarray  # [0.95, 0.88...]
    class_id: np.ndarray  # [1, 1, 0...]


class RFDETRMedium:
    """
    Wrapper for the actual RF-DETR library (non-Ultralytics).
    Loads the model and normalizes the output for STAGS.
    """

    def __init__(self, checkpoint_path="rfdetr_r50_medium.pth", device="cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        print(f"🚀 Loading RF-DETR (Native) on {self.device}...")

        # -----------------------------------------------------------
        # TODO: POINT THIS TO YOUR ACTUAL MODEL LOADING LOGIC
        # -----------------------------------------------------------
        # If you have a config + checkpoint system:
        # self.model = build_rfdetr(config_path)
        # checkpoint = torch.load(checkpoint_path, map_location=self.device)
        # self.model.load_state_dict(checkpoint['model'])

        # GENERIC LOADER (Assuming standard Torch Hub or direct class instantiation)
        # Replace 'YourModelClass' with the actual class name from your library
        try:
            # Placeholder: We try to load a standard structure
            self.model = torch.load(checkpoint_path, map_location=self.device)
            # If it's a dict (state_dict), you need to instantiate the class first:
            # self.model = RFDETRBase(backbone='resnet50')
            # self.model.load_state_dict(torch.load(checkpoint_path)['model'])
        except Exception as e:
            print(f"⚠️ Native Model Load Failed: {e}")
            print("ℹ️ Using Dummy Model for Pipeline Testing (Remove this in production!)")
            self.model = None  # Flag to use dummy logic if real weights aren't present

        if self.model:
            self.model.to(self.device)
            self.model.eval()

    def predict(self, frame: np.ndarray, threshold: float = 0.5) -> Detections:
        """
        Run inference on a single frame.
        Input: BGR numpy array (OpenCV standard)
        """
        h, w, _ = frame.shape

        # Preprocess (Standard PyTorch Transforms)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(self.device)  # Add batch dim

        # Inference
        if self.model:
            with torch.no_grad():
                outputs = self.model(img_tensor)
                # Parse specific RF-DETR output structure here
                # Standard DETR output: outputs['pred_logits'], outputs['pred_boxes']

                # Convert logits to probs
                probas = outputs['pred_logits'].softmax(-1)[0, :, :-1]
                keep = probas.max(-1).values > threshold

                # Convert boxes (cx, cy, w, h) -> (x1, y1, x2, y2)
                boxes_cxcywh = outputs['pred_boxes'][0, keep]
                boxes_xyxy = self.box_cxcywh_to_xyxy(boxes_cxcywh)

                # Scale boxes to image size
                scale_fct = torch.tensor([w, h, w, h], device=self.device)
                boxes_xyxy = boxes_xyxy * scale_fct

                final_boxes = boxes_xyxy.cpu().numpy()
                final_scores = probas[keep].max(-1).values.cpu().numpy()
                final_cls = probas[keep].argmax(-1).cpu().numpy()
        else:
            # Dummy return if model failed to load (for pipeline testing)
            return Detections(
                xyxy=np.empty((0, 4)),
                confidence=np.empty((0,)),
                class_id=np.empty((0,))
            )

        return Detections(
            xyxy=final_boxes,
            confidence=final_scores,
            class_id=final_cls
        )

    def box_cxcywh_to_xyxy(self, x):
        x_c, y_c, w, h = x.unbind(-1)
        b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
             (x_c + 0.5 * w), (y_c + 0.5 * h)]
        return torch.stack(b, dim=-1)