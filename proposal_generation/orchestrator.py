import os
import sys
import zipfile
import argparse
import logging
from pathlib import Path
from tqdm import tqdm
import json
import torch
import shutil

# -----------------------------------------------------------------------------
# 1. PATH SETUP (Crucial for imports)
# -----------------------------------------------------------------------------
# Forces the script to look in the current directory for modules like 'rfdetr'
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# -----------------------------------------------------------------------------
# 2. IMPORTS
# -----------------------------------------------------------------------------
try:
    from tools.rename_resize import process_videos as rename_resize_videos
    from tools.clip_video import clip_video
    from tools.stags_extractor import STAGSExtractor
    from tools.workpackage_builder import WorkPackageBuilder
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("   Ensure you have 'rfdetr.py' in root and 'tools/' folder with scripts.")
    sys.exit(1)

# -----------------------------------------------------------------------------
# 3. LOGGING CONFIGURATION
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("Orchestrator")


# -----------------------------------------------------------------------------
# 4. MAIN PIPELINE LOGIC
# -----------------------------------------------------------------------------
def run_pipeline(zip_input_path, output_root, batch_name, annotators):
    """
    Full End-to-End Pipeline:
    1. Ingest Raw ZIP -> 2. Preprocess (Resize/Clip) -> 3. STAGS Extraction -> 4. Build Work Packages
    """

    # --- A. Directory Setup ---
    base_dir = Path(output_root) / batch_name
    dirs = {
        "raw": base_dir / "01_raw",
        "resized": base_dir / "02_resized",
        "clipped": base_dir / "03_clipped",
        "staging": base_dir / "04_staging_data",  # Where STAGS dumps images/jsons
        "packages": base_dir / "05_work_packages"  # Final Zips for distribution
    }

    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info(f"🚀 STARTING PIPELINE: {batch_name}")
    logger.info(f"👥 Annotators ({len(annotators)}): {', '.join(annotators)}")
    logger.info("=" * 60)

    # --- B. Preprocessing ---
    if not any(dirs["raw"].iterdir()):  # Only unzip if empty (resume capability)
        logger.info("📦 [Step 1/4] Unzipping Raw Data...")
        with zipfile.ZipFile(zip_input_path, 'r') as zf:
            zf.extractall(dirs["raw"])
    else:
        logger.info("ℹ️  [Step 1/4] Raw data already unzipped, skipping.")

    logger.info("🔧 [Step 1.5/4] Standardizing Videos (Resize -> Clip)...")
    # Resize to 720p
    rename_resize_videos(str(dirs["raw"]), str(dirs["resized"]))
    # Chunk into 15s clips
    clip_video(str(dirs["resized"]), str(dirs["clipped"]))

    # --- C. STAGS Extraction ---
    logger.info("🧠 [Step 2/4] Executing STAGS Protocol (Smart Anchor + Tracking)...")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"   Using Device: {device.upper()}")

    # Initialize the Engine
    extractor = STAGSExtractor(device=device, delta_seconds=2.0)

    all_clips = sorted(list(dirs["clipped"].rglob("*.mp4")))
    success_count = 0

    # Process Loop
    for clip_path in tqdm(all_clips, desc="STAGS Extraction"):
        json_output_path = dirs["staging"] / f"{clip_path.stem}.json"

        # Skip if already done (Resume capability)
        if json_output_path.exists():
            success_count += 1
            continue

        try:
            # Extract 3 frames + JSON
            data = extractor.process_clip(str(clip_path), str(dirs["staging"]))

            if data:
                with open(json_output_path, 'w') as f:
                    json.dump(data, f, indent=2)
                success_count += 1
        except Exception as e:
            logger.error(f"❌ Error processing {clip_path.name}: {e}")

    logger.info(f"   Extraction Result: {success_count}/{len(all_clips)} clips successful.")

    if success_count == 0:
        logger.error("❌ Critical Failure: No clips were processed. Aborting.")
        return

    # --- D. Packaging ---
    logger.info("📦 [Step 3/4] Building Consolidated Work Packages...")

    builder = WorkPackageBuilder(source_dir=dirs["staging"], output_dir=dirs["packages"])

    # Determine Strategy based on team size
    current_strategy = 'pairwise' if len(annotators) >= 2 else 'saturation'
    logger.info(f"   Assignment Strategy: {current_strategy.upper()}")

    builder.build_packages(
        annotators=annotators,
        batch_name=batch_name,
        strategy=current_strategy,
        max_clips_per_zip=50  # Hardcoded standard for daily workload
    )

    # --- E. Completion ---
    manifest_path = dirs["packages"] / f"{batch_name}_QC_Manifest.json"

    print("\n" + "=" * 60)
    print(f"✅ PIPELINE COMPLETE: {batch_name}")
    print("=" * 60)
    print(f"📂 Output Folder:  {dirs['packages']}")
    print(f"📜 Master Manifest: {manifest_path}")
    print("\n[NEXT STEPS]")
    print("1. Distribute ZIP files to annotators.")
    print("2. Annotators Load Project -> Annotate -> Export CSV.")
    print("3. Run 'tools/qc_calculator.py' with the Master Manifest to check quality.")
    print("=" * 60)


# -----------------------------------------------------------------------------
# 5. ENTRY POINT
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Industrial Video Annotation Orchestrator (STAGS Protocol)")
    parser.add_argument("--input_zip", required=True, help="Path to source ZIP file (e.g. uploads/cctv.zip)")
    parser.add_argument("--batch_name", required=True, help="Unique name for this batch (e.g. Batch_01)")
    parser.add_argument("--annotators", required=True, help="Comma-separated list (e.g. UserA,UserB,UserC)")
    parser.add_argument("--output_dir", default="outputs", help="Root directory for outputs")

    args = parser.parse_args()

    # Clean and parse annotator list
    annotator_list = [a.strip() for a in args.annotators.split(',') if a.strip()]

    if not os.path.exists(args.input_zip):
        logger.error(f"Input file not found: {args.input_zip}")
        sys.exit(1)

    run_pipeline(args.input_zip, args.output_dir, args.batch_name, annotator_list)