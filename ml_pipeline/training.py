"""
Model training and retraining pipeline
"""
import logging
from pathlib import Path
from typing import List, Dict
import json
from datetime import datetime
from ml_pipeline.auto_labeling import ImageAnnotation
import yaml

logger = logging.getLogger(__name__)

class ModelTrainer:
    """Handles model training and retraining"""
    
    def __init__(self, config):
        """
        Initialize trainer
        
        Args:
            config: SystemConfig object
        """
        self.config = config
        self.training_history = []
        
    def prepare_dataset_yaml(self, dataset_dir: Path, class_names: List[str]) -> Path:
        """
        Create YOLO dataset.yaml for training
        
        Args:
            dataset_dir: Directory containing train/val/test splits
            class_names: List of class names
            
        Returns:
            Path to created dataset.yaml
        """
        yaml_content = {
            'path': str(dataset_dir),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(class_names),
            'names': {i: name for i, name in enumerate(class_names)}
        }
        
        yaml_path = dataset_dir / 'dataset.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f)
            
        logger.info(f"Created dataset.yaml: {yaml_path}")
        return yaml_path
    
    def train_model(self, model, dataset_yaml: Path, model_save_dir: Path) -> Dict:
        """
        Train a YOLO model
        
        Args:
            model: YOLOv8 model
            dataset_yaml: Path to dataset.yaml
            model_save_dir: Directory to save trained model
            
        Returns:
            Training metrics dictionary
        """
        logger.info("Starting model training...")
        
        try:
            results = model.train(
                data=str(dataset_yaml),
                epochs=self.config.training.epochs,
                batch=self.config.training.batch_size,
                imgsz=self.config.model.input_size,
                device=self.config.training.device,
                patience=self.config.training.patience,
                save=True,
                project=str(model_save_dir),
                name='runs',
                seed=self.config.training.seed,
                verbose=True
            )
            
            training_metrics = {
                'timestamp': datetime.now().isoformat(),
                'status': 'completed',
                'epochs': self.config.training.epochs,
                'dataset_yaml': str(dataset_yaml),
                'results': {
                    'mAP50': float(results.box.map50) if hasattr(results.box, 'map50') else None,
                    'mAP50_95': float(results.box.map) if hasattr(results.box, 'map') else None,
                }
            }
            
            self.training_history.append(training_metrics)
            logger.info(f"Training completed: {training_metrics}")
            
            return training_metrics
            
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            training_metrics = {
                'timestamp': datetime.now().isoformat(),
                'status': 'failed',
                'error': str(e)
            }
            self.training_history.append(training_metrics)
            return training_metrics
    
    def create_yolo_annotations(self, annotations: List[ImageAnnotation], 
                               output_dir: Path, class_names: List[str]) -> None:
        """
        Convert annotations to YOLO format (.txt files)
        
        Args:
            annotations: List of ImageAnnotation objects
            output_dir: Directory to save YOLO format annotations
            class_names: List of class names (for mapping class_id)
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for annotation in annotations:
            image_name = Path(annotation.image_path).stem
            yolo_txt_path = output_dir / f"{image_name}.txt"
            
            with open(yolo_txt_path, 'w') as f:
                for box in annotation.boxes:
                    # YOLO format: class_id center_x center_y width height (normalized to 0-1)
                    img_width, img_height = annotation.image_size
                    
                    center_x_norm = box.x / img_width
                    center_y_norm = box.y / img_height
                    width_norm = box.width / img_width
                    height_norm = box.height / img_height
                    
                    # Clamp to valid range
                    center_x_norm = max(0, min(1, center_x_norm))
                    center_y_norm = max(0, min(1, center_y_norm))
                    width_norm = max(0, min(1, width_norm))
                    height_norm = max(0, min(1, height_norm))
                    
                    f.write(f"{box.class_id} {center_x_norm:.6f} {center_y_norm:.6f} "
                           f"{width_norm:.6f} {height_norm:.6f}\\n")
            
            logger.debug(f"Created YOLO annotation: {yolo_txt_path}")
    
    def save_training_history(self, history_path: Path) -> None:
        """Save training history to JSON"""
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        logger.info(f"Saved training history: {history_path}")
    
    def get_training_stats(self) -> Dict:
        """Get summary statistics of training history"""
        if not self.training_history:
            return {}
        
        completed = [h for h in self.training_history if h['status'] == 'completed']
        failed = [h for h in self.training_history if h['status'] == 'failed']
        
        return {
            'total_training_runs': len(self.training_history),
            'successful': len(completed),
            'failed': len(failed),
            'last_trained': self.training_history[-1]['timestamp'] if self.training_history else None
        }

class DatasetPreparer:
    """Handles dataset preparation and splitting"""
    
    @staticmethod
    def split_dataset(images_dir: Path, annotations_dir: Path, 
                     split_ratio: Dict[str, float] = {'train': 0.7, 'val': 0.15, 'test': 0.15},
                     output_dir: Path = None) -> Dict[str, Path]:
        """
        Split dataset into train/val/test sets
        
        Args:
            images_dir: Directory containing images
            annotations_dir: Directory containing YOLO annotations
            split_ratio: Ratio for train/val/test split
            output_dir: Where to create the split dataset
            
        Returns:
            Dictionary with paths to train/val/test directories
        """
        import os
        import random
        import shutil
        
        if output_dir is None:
            output_dir = images_dir.parent / "splits"
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all image files
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        random.shuffle(image_files)
        
        # Calculate split indices
        total = len(image_files)
        train_idx = int(total * split_ratio['train'])
        val_idx = train_idx + int(total * split_ratio['val'])
        
        splits = {
            'train': image_files[:train_idx],
            'val': image_files[train_idx:val_idx],
            'test': image_files[val_idx:]
        }
        
        # Create directories and copy files
        split_dirs = {}
        for split_name, files in splits.items():
            split_dir = output_dir / split_name
            images_split_dir = split_dir / 'images'
            labels_split_dir = split_dir / 'labels'
            
            images_split_dir.mkdir(parents=True, exist_ok=True)
            labels_split_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy images and corresponding annotations
            for img_file in files:
                shutil.copy2(img_file, images_split_dir / img_file.name)
                
                # Copy corresponding annotation
                ann_file = annotations_dir / f"{img_file.stem}.txt"
                if ann_file.exists():
                    shutil.copy2(ann_file, labels_split_dir / ann_file.name)
            
            split_dirs[split_name] = split_dir
            logger.info(f"{split_name.upper()}: {len(files)} images")
        
        return split_dirs
