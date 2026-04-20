"""
Batch auto-labeling script
Usage: python auto_label_batch.py --input data/unlabeled --batch-size 32
"""
import argparse
import logging
from pathlib import Path
import sys
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.config import SystemConfig
from ml_pipeline.auto_labeling import AutoLabelingEngine
from ml_pipeline.confidence_filter import ConfidenceFilter, ActiveLearner
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description='Auto-label batch of images')
    parser.add_argument('--input', type=Path, default=None,
                       help='Input directory with unlabeled images')
    parser.add_argument('--model', type=Path, default=None,
                       help='Path to trained model')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for inference')
    parser.add_argument('--confidence-threshold', type=float, default=0.25,
                       help='YOLO confidence threshold')
    parser.add_argument('--active-learning', action='store_true', default=True,
                       help='Use active learning strategies')
    parser.add_argument('--cluster-samples', type=int, default=2,
                       help='Samples per cluster for active learning')
    
    args = parser.parse_args()
    
    config = SystemConfig()
    
    # Get input directory
    input_dir = args.input or config.data.images_unlabeled_dir
    input_dir = Path(input_dir)
    
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)
    
    # Get model path
    model_path = args.model or (config.data.models_dir / "bootstrap_model.pt")
    
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        logger.info("Run QUICKSTART.py to download MinneApple and train bootstrap model")
        sys.exit(1)
    
    logger.info("=" * 70)
    logger.info("🍎 AUTO-LABEL BATCH")
    logger.info("=" * 70)
    
    # Load model
    logger.info(f"Loading model: {model_path}")
    model = YOLO(str(model_path))
    
    # Initialize auto-labeler
    auto_labeler = AutoLabelingEngine(model, config)
    
    # Get images
    image_files = list(input_dir.glob('*.jpg')) + list(input_dir.glob('*.png')) + \
                  list(input_dir.glob('*.JPG')) + list(input_dir.glob('*.PNG'))
    
    if not image_files:
        logger.warning(f"No images found in {input_dir}")
        sys.exit(1)
    
    logger.info(f"Found {len(image_files)} images to label")
    
    # Auto-label batch
    logger.info("\n📝 Running inference...")
    annotations = auto_labeler.auto_label_batch(image_files)
    
    # Save annotations
    logger.info("\n💾 Saving annotations...")
    auto_labeler.save_annotations(annotations, config.data.annotations_dir)
    
    # Filter by confidence
    logger.info("\n🔍 Filtering predictions by confidence...")
    confidence_filter = ConfidenceFilter(config)
    filtered = confidence_filter.filter_annotations(annotations)
    
    # Get statistics
    stats = confidence_filter.calculate_reduction_stats(filtered)
    
    logger.info("\n" + "=" * 70)
    logger.info("📊 RESULTS")
    logger.info("=" * 70)
    logger.info(f"Total images processed: {stats['total_predictions']}")
    logger.info(f"\n✓ AUTO-ACCEPTED (confidence > {config.confidence.high_confidence_threshold}):")
    logger.info(f"   {stats['auto_accepted']} images ({stats['auto_accepted']/stats['total_predictions']*100:.1f}%)")
    
    logger.info(f"\n✗ AUTO-REJECTED (confidence < {config.confidence.low_confidence_threshold}):")
    logger.info(f"   {stats['auto_rejected']} images ({stats['auto_rejected']/stats['total_predictions']*100:.1f}%)")
    
    logger.info(f"\n⚠️  NEEDS HUMAN REVIEW ({config.confidence.low_confidence_threshold}-{config.confidence.high_confidence_threshold}):")
    logger.info(f"   {stats['needs_review']} images ({stats['review_percentage']:.1f}%)")
    
    logger.info(f"\n💡 EFFORT REDUCTION: {stats['effort_reduction_pct']:.1f}%")
    logger.info(f"   (You only need to review {stats['review_percentage']:.1f}% of predictions!)")
    
    # Apply active learning if requested
    if args.active_learning and filtered['review_needed']:
        logger.info("\n" + "=" * 70)
        logger.info("🧠 ACTIVE LEARNING - Cluster-based Sampling")
        logger.info("=" * 70)
        
        review_items = filtered['review_needed']
        sampled = ActiveLearner.cluster_based_sampling(review_items, args.cluster_samples)
        
        further_reduction = (1 - len(sampled) / len(review_items)) * 100
        logger.info(f"Original review items: {len(review_items)}")
        logger.info(f"After clustering: {len(sampled)}")
        logger.info(f"Further reduction: {further_reduction:.1f}%")
        
        total_effort_reduction = (1 - len(sampled) / stats['total_predictions']) * 100
        logger.info(f"\nCOMBINED EFFORT REDUCTION: {total_effort_reduction:.1f}%")
    
    # Save results
    logger.info("\n" + "=" * 70)
    logger.info("📁 OUTPUT FILES")
    logger.info("=" * 70)
    logger.info(f"Annotations: {config.data.annotations_dir}")
    logger.info(f"Next step: Review uncertain predictions in web UI")
    logger.info(f"Command: python scripts/review_server.py")
    
    logger.info("\n✓ Auto-labeling complete!")


if __name__ == "__main__":
    main()
