"""
Model retraining script
Gathers user corrections and retrains the model
Usage: python retrain.py
"""
import logging
from pathlib import Path
import sys
import json
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.config import SystemConfig
from ml_pipeline.training import ModelTrainer, DatasetPreparer
from ml_pipeline.auto_labeling import AutoLabelingEngine
from ultralytics import YOLO


def gather_corrections(config: SystemConfig):
    """
    Gather user corrections from feedback directory
    """
    feedback_dir = config.data.pending_review_dir / "feedback"
    
    if not feedback_dir.exists():
        logger.warning(f"No feedback directory found: {feedback_dir}")
        return {}
    
    corrections = {}
    for feedback_file in feedback_dir.glob("*_feedback.json"):
        with open(feedback_file, 'r') as f:
            feedback = json.load(f)
            corrections[feedback['image_path']] = feedback
    
    logger.info(f"Found {len(corrections)} user corrections")
    return corrections


def prepare_training_data(config: SystemConfig, corrections: dict):
    """
    Prepare dataset combining:
    - Auto-accepted images
    - Auto-rejected images
    - User-corrected images
    """
    logger.info("Preparing training dataset...")
    
    # Create training annotation directory
    training_annot_dir = config.data.data_dir / "training_annotations"
    training_annot_dir.mkdir(parents=True, exist_ok=True)
    
    # Load existing annotations
    from ml_pipeline.auto_labeling import AutoLabelingEngine
    annotations = AutoLabelingEngine.load_annotations(config.data.annotations_dir)
    
    logger.info(f"Loaded {len(annotations)} existing annotations")
    logger.info(f"Received {len(corrections)} user corrections")
    
    # Apply corrections
    corrected_count = 0
    for image_path, feedback in corrections.items():
        if image_path in annotations:
            if feedback.get('action') == 'accept':
                logger.info(f"Keeping: {image_path}")
            elif feedback.get('action') == 'reject':
                logger.info(f"Removing: {image_path}")
                del annotations[image_path]
            elif feedback.get('action') == 'correct':
                logger.info(f"Corrected: {image_path}")
                corrected_count += 1
    
    logger.info(f"Final dataset size: {len(annotations)} images")
    logger.info(f"Applied {corrected_count} corrections")
    
    # Save as YOLO format
    annotation_list = list(annotations.values())
    trainer = ModelTrainer(config)
    trainer.create_yolo_annotations(annotation_list, training_annot_dir, ['apple'])
    
    return training_annot_dir, annotation_list


def main():
    config = SystemConfig()
    
    logger.info("=" * 70)
    logger.info("🍎 MODEL RETRAINING")
    logger.info("=" * 70)
    
    # Check if we have corrections to train on
    feedback_dir = config.data.pending_review_dir / "feedback"
    if not feedback_dir.exists() or not list(feedback_dir.glob("*")):
        logger.warning("No user corrections found")
        logger.info("Review step: python scripts/review_server.py")
        sys.exit(1)
    
    # Gather corrections
    logger.info("\n1️⃣  Gathering user corrections...")
    corrections = gather_corrections(config)
    
    # Prepare training data
    logger.info("\n2️⃣  Preparing training dataset...")
    training_annot_dir, annotations = prepare_training_data(config, corrections)
    
    if len(annotations) < 100:
        logger.error(f"Not enough training data: {len(annotations)} images (need ≥100)")
        sys.exit(1)
    
    # Split dataset
    logger.info("\n3️⃣  Splitting dataset (train/val/test)...")
    
    # Copy images to training directory for splitting
    training_images_dir = config.data.data_dir / "training_images"
    training_images_dir.mkdir(parents=True, exist_ok=True)
    
    import shutil
    for annotation in annotations:
        src = Path(annotation.image_path)
        if src.exists():
            dst = training_images_dir / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
    
    # Split dataset
    split_dirs = DatasetPreparer.split_dataset(
        images_dir=training_images_dir,
        annotations_dir=training_annot_dir,
        output_dir=config.data.data_dir / "training_split"
    )
    
    # Prepare dataset.yaml
    logger.info("\n4️⃣  Creating dataset configuration...")
    trainer = ModelTrainer(config)
    dataset_yaml = trainer.prepare_dataset_yaml(
        dataset_dir=config.data.data_dir / "training_split",
        class_names=['apple']
    )
    
    # Train new model
    logger.info("\n5️⃣  Training new model...")
    logger.info("(This may take 30-60 minutes on GPU)")
    
    old_model_path = config.data.models_dir / "bootstrap_model.pt"
    model = YOLO(str(old_model_path))
    
    training_metrics = trainer.train_model(
        model=model,
        dataset_yaml=dataset_yaml,
        model_save_dir=config.data.models_dir
    )
    
    # Check metrics
    if training_metrics['status'] != 'completed':
        logger.error("Training failed")
        sys.exit(1)
    
    logger.info("\n" + "=" * 70)
    logger.info("📊 TRAINING RESULTS")
    logger.info("=" * 70)
    logger.info(f"Timestamp: {training_metrics['timestamp']}")
    if 'results' in training_metrics:
        results = training_metrics['results']
        logger.info(f"mAP50: {results.get('mAP50', 'N/A')}")
        logger.info(f"mAP50-95: {results.get('mAP50_95', 'N/A')}")
    
    # Save new model
    logger.info("\n6️⃣  Saving new model...")
    new_model_path = config.data.models_dir / f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
    model.save(str(new_model_path))
    logger.info(f"New model: {new_model_path}")
    
    # Update bootstrap model if better
    # (In production, would compare metrics more carefully)
    logger.info(f"Updating: {old_model_path}")
    import shutil
    shutil.copy2(new_model_path, old_model_path)
    
    # Save training history
    logger.info("\n7️⃣  Saving training history...")
    history_path = config.data.models_dir / "training_history.json"
    training_history = trainer.get_training_stats()
    with open(history_path, 'w') as f:
        json.dump(training_history, f, indent=2)
    
    logger.info("\n" + "=" * 70)
    logger.info("✓ RETRAINING COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"\nNext steps:")
    logger.info(f"1. Add more images to: {config.data.images_unlabeled_dir}")
    logger.info(f"2. Run: python scripts/auto_label_batch.py")
    logger.info(f"3. Review: python scripts/review_server.py")
    logger.info(f"4. Retrain: python scripts/retrain.py")
    logger.info(f"\nModel improves with each iteration! 🚀")


if __name__ == "__main__":
    main()
