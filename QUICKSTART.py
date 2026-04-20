"""
Quick-start script for the resilient labeling system
Demonstrates the complete workflow:
1. Bootstrap with MinneApple
2. Auto-label new images
3. Review uncertain predictions
4. Retrain model
"""
import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.config import SystemConfig
from ml_pipeline.bootstrap import bootstrap_with_minneapple, MinneAppleDataset, BootstrapTrainer
from ml_pipeline.auto_labeling import AutoLabelingEngine
from ml_pipeline.confidence_filter import ConfidenceFilter, ActiveLearner


def step1_bootstrap():
    """Step 1: Bootstrap with MinneApple dataset"""
    logger.info("=" * 60)
    logger.info("STEP 1: BOOTSTRAP WITH MINNEAPPLE")
    logger.info("=" * 60)
    
    config = SystemConfig()
    
    try:
        # Download and train on MinneApple
        model_path = bootstrap_with_minneapple(config, config.data.data_dir)
        logger.info(f"✓ Bootstrap complete! Model: {model_path}")
        return model_path
    except Exception as e:
        logger.error(f"Bootstrap failed: {str(e)}")
        logger.info("To manually download MinneApple:")
        logger.info("Visit: https://conservancy.umn.edu/handle/11299/206575")
        return None


def step2_auto_label(model_path: Path):
    """Step 2: Auto-label new images"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: AUTO-LABEL NEW IMAGES")
    logger.info("=" * 60)
    
    from ultralytics import YOLO
    
    config = SystemConfig()
    
    # Load trained model
    model = YOLO(str(model_path))
    auto_labeler = AutoLabelingEngine(model, config)
    
    # Get unlabeled images
    image_files = list(config.data.images_unlabeled_dir.glob('*.jpg')) + \
                  list(config.data.images_unlabeled_dir.glob('*.png'))
    
    if not image_files:
        logger.warning("No images found in unlabeled directory")
        logger.info(f"Add images to: {config.data.images_unlabeled_dir}")
        return None
    
    logger.info(f"Auto-labeling {len(image_files)} images...")
    annotations = auto_labeler.auto_label_batch(image_files)
    
    # Save annotations
    auto_labeler.save_annotations(annotations, config.data.annotations_dir)
    logger.info(f"✓ Auto-labeled {len(annotations)} images")
    
    return annotations


def step3_filter_and_review(annotations):
    """Step 3: Filter by confidence and prepare for review"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: CONFIDENCE FILTERING & ACTIVE LEARNING")
    logger.info("=" * 60)
    
    config = SystemConfig()
    confidence_filter = ConfidenceFilter(config)
    
    # Filter annotations
    filtered = confidence_filter.filter_annotations(annotations)
    
    # Get statistics
    stats = confidence_filter.calculate_reduction_stats(filtered)
    
    logger.info(f"\n📊 FILTERING RESULTS:")
    logger.info(f"   Auto-accepted: {stats['auto_accepted']} ({stats['auto_accepted']/stats['total_predictions']*100:.1f}%)")
    logger.info(f"   Auto-rejected: {stats['auto_rejected']} ({stats['auto_rejected']/stats['total_predictions']*100:.1f}%)")
    logger.info(f"   Needs review:  {stats['needs_review']} ({stats['review_percentage']:.1f}%)")
    logger.info(f"   Effort reduction: {stats['effort_reduction_pct']:.1f}%")
    
    # Apply active learning - cluster-based sampling
    review_items = filtered['review_needed']
    if review_items:
        logger.info(f"\n🧠 ACTIVE LEARNING - Cluster-based sampling:")
        sampled = ActiveLearner.cluster_based_sampling(review_items, samples_per_cluster=2)
        logger.info(f"   Reduced review items: {len(review_items)} → {len(sampled)}")
    
    return filtered, stats


def step4_review_workflow():
    """Step 4: Start review server"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: HUMAN REVIEW WORKFLOW")
    logger.info("=" * 60)
    
    logger.info("""
    🚀 Starting FastAPI backend for human review...
    
    Commands:
    
    1. Start backend:
       cd backend
       python -m uvicorn main:app --reload --port 8000
    
    2. Start frontend (in new terminal):
       cd frontend
       npm start
    
    3. Access at:
       http://localhost:3000
    
    Workflow:
    ✓ Upload images → Auto-label → Review uncertain ones → Accept/Correct → Retrain
    """)


def step5_retrain_model():
    """Step 5: Retrain with user corrections"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: RETRAINING PIPELINE")
    logger.info("=" * 60)
    
    logger.info("""
    After reviewing images and collecting corrections:
    
    1. Corrections are saved in: data/pending_review/feedback/
    2. Accepted images moved to: data/labeled/
    3. Run retraining:
       python scripts/retrain.py
    
    This will:
    • Gather all accepted + corrected annotations
    • Create YOLO format dataset
    • Split into train/val/test
    • Train new model
    • Compare metrics vs old model
    • Use new model if improved
    
    Continuous loop:
    [Better model] → [Better auto-labels] → [Less review work] → [More training data]
    """)


def print_system_architecture():
    """Print system architecture diagram"""
    architecture = """
╔════════════════════════════════════════════════════════════════╗
║        RESILIENT DATA LABELING SYSTEM ARCHITECTURE             ║
╚════════════════════════════════════════════════════════════════╝

    [Upload Images]
           ↓
    [Auto-Label Engine]  ← YOLO Model (trained on MinneApple)
           ↓
    [Confidence Filter]  ← Filters by: high, medium, low confidence
           ↓
    [Active Learning]    ← Cluster-based sampling to reduce work
           ↓
    ┌──────────────────────────────────────┐
    │  HIGH CONFIDENCE  → AUTO-ACCEPT       │
    │  LOW CONFIDENCE   → AUTO-REJECT       │
    │  MEDIUM CONF      → HUMAN REVIEW      │
    └──────────────────────────────────────┘
           ↓
    [Web Review UI]      ← React component, shows only uncertain boxes
           ↓
    [User Feedback]      ← Accept / Correct / Reject
           ↓
    [Retraining Pipeline] ← Automatically retrains model
           ↓
    [Better Model]       ← Loop back to step 1


📊 EFFORT REDUCTION EXAMPLE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Without system:
  Label 1000 images = 50-100 hours of work

With this system:
  • Auto-label 1000 images = 5 minutes
  • Filter by confidence:
    - 600 images auto-accepted (conf > 0.80)
    - 200 images auto-rejected (conf < 0.40)
    - 200 images need review (0.40-0.80 conf)
  • Review 200 uncertain = 5-10 hours
  • Retrain = 30 mins
  • Better model → next iteration faster!

TOTAL EFFORT: ~15 hours (70% reduction!)
Plus: model keeps improving each iteration


🔄 ACTIVE LEARNING STRATEGIES IMPLEMENTED:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✓ Confidence thresholding
  Only show predictions in "uncertain" zone

✓ Cluster-based sampling  
  Group similar predictions, review 1 per cluster

✓ Uncertainty prioritization
  Show most uncertain predictions first

Optional:
  • Ensemble disagreement detection (2 models)
  • Weak supervision (heuristics + ML)
  • Semi-supervised learning


📈 PERFORMANCE TRACKING:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Each iteration logs:
  • Model mAP scores
  • Labeling effort (images/hour)
  • Confidence distribution shifts
  • Annotation quality metrics
  • Training time & convergence
"""
    print(architecture)


def main():
    """Main quick-start workflow"""
    print_system_architecture()
    
    config = SystemConfig()
    
    logger.info("\n🍎 MINNEAPPLE LABELING SYSTEM - QUICK START")
    logger.info("=" * 60)
    
    # Step 1: Bootstrap
    model_path = step1_bootstrap()
    if not model_path:
        logger.error("Bootstrap failed. Please download MinneApple manually.")
        sys.exit(1)
    
    # Step 2: Auto-label (demo only - no images yet)
    logger.info("\n💡 To continue with your own images:")
    logger.info(f"1. Add images to: {config.data.images_unlabeled_dir}")
    logger.info("2. Run: python scripts/auto_label_batch.py")
    logger.info("3. Then run: python scripts/review_server.py")
    
    logger.info("\n" + "=" * 60)
    logger.info("✓ System ready! See instructions above.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
