"""
MinneApple dataset handler and bootstrapping
Download and prepare MinneApple dataset for initial model training
"""
import logging
import json
from pathlib import Path
from typing import List, Dict, Tuple
import requests
import zipfile
import shutil
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)

class MinneAppleDataset:
    """Handler for MinneApple dataset"""
    
    # MinneApple dataset info - from https://github.com/nicolaihaeni/MinneApple
    # Dataset download: https://conservancy.umn.edu/handle/11299/206575
    # Direct download links tried in order
    DATASET_URLS = [
        "https://conservancy.umn.edu/bitstream/handle/11299/206575/MinneApple.zip",
        "https://conservancy.umn.edu/bitstream/handle/11299/206214/MinneApple.zip",
    ]
    DATASET_NAME = "MinneApple"
    GITHUB_REPO = "https://github.com/nicolaihaeni/MinneApple"
    MANUAL_DOWNLOAD = "https://conservancy.umn.edu/handle/11299/206575"
    
    def __init__(self, data_dir: Path):
        """
        Initialize MinneApple dataset handler
        
        Args:
            data_dir: Base directory to download and process dataset
        """
        self.data_dir = Path(data_dir)
        self.dataset_dir = self.data_dir / "MinneApple"
        self.raw_dir = self.dataset_dir / "raw"
        self.processed_dir = self.dataset_dir / "processed"
        
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"MinneApple Dataset Handler initialized")
        logger.info(f"Reference: {self.GITHUB_REPO}")
    
    def download_dataset(self) -> Path:
        """
        Download MinneApple dataset
        
        Returns:
            Path to downloaded zip file
        """
        zip_path = self.raw_dir / f"{self.DATASET_NAME}.zip"
        
        if zip_path.exists():
            logger.info(f"Dataset already downloaded: {zip_path}")
            return zip_path
        
        # Try each URL in order
        for url in self.DATASET_URLS:
            logger.info(f"Downloading MinneApple dataset from {url}...")
            
            try:
                response = requests.get(url, stream=True, timeout=30)
                response.raise_for_status()
                
                total_size = int(response.headers.get('content-length', 0))
                downloaded = 0
                
                with open(zip_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_size:
                                progress = (downloaded / total_size) * 100
                                logger.info(f"Download progress: {progress:.1f}%")
                
                logger.info(f"Downloaded: {zip_path}")
                return zip_path
                
            except Exception as e:
                logger.warning(f"Failed to download from {url}: {str(e)}")
                if zip_path.exists():
                    zip_path.unlink()  # Remove partial download
                continue
        
        logger.error("All download URLs failed")
        raise Exception("Failed to download MinneApple dataset from all available URLs")
    
    def extract_dataset(self, zip_path: Path) -> Path:
        """
        Extract MinneApple dataset
        
        Args:
            zip_path: Path to zip file
            
        Returns:
            Path to extracted dataset
        """
        extract_dir = self.raw_dir / self.DATASET_NAME
        
        if extract_dir.exists():
            logger.info(f"Dataset already extracted: {extract_dir}")
            return extract_dir
        
        logger.info(f"Extracting dataset to {extract_dir}...")
        
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.raw_dir)
            
            logger.info("Dataset extracted successfully")
            return extract_dir
            
        except Exception as e:
            logger.error(f"Failed to extract dataset: {str(e)}")
            raise
    
    def convert_to_yolo_format(self) -> Tuple[Path, Path]:
        """
        Convert MinneApple annotations to YOLO format
        MinneApple uses JSON annotations, convert to YOLO .txt format
        
        Returns:
            Tuple of (images_dir, labels_dir)
        """
        extract_dir = self.raw_dir / self.DATASET_NAME
        
        # MinneApple structure typically has:
        # images/ and annotations/ directories
        images_source = extract_dir / "images"
        annotations_source = extract_dir / "annotations"
        
        if not images_source.exists():
            # Try alternate structure
            images_source = extract_dir / "IMAGES"
        if not annotations_source.exists():
            annotations_source = extract_dir / "ANNOTATIONS"
        
        if not images_source.exists():
            raise FileNotFoundError(f"Images directory not found in {extract_dir}")
        
        # Create YOLO format directories
        yolo_images_dir = self.processed_dir / "images"
        yolo_labels_dir = self.processed_dir / "labels"
        yolo_images_dir.mkdir(parents=True, exist_ok=True)
        yolo_labels_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Converting to YOLO format...")
        
        # Copy images
        for img_file in images_source.glob("*.jpg"):
            dst = yolo_images_dir / img_file.name
            shutil.copy2(img_file, dst)
        for img_file in images_source.glob("*.png"):
            dst = yolo_images_dir / img_file.name
            shutil.copy2(img_file, dst)
        
        # Convert JSON annotations to YOLO format
        if annotations_source.exists():
            for json_file in annotations_source.glob("*.json"):
                self._convert_annotation_file(json_file, yolo_labels_dir, yolo_images_dir)
        
        logger.info(f"Conversion complete: {len(list(yolo_images_dir.glob('*')))} images")
        return yolo_images_dir, yolo_labels_dir
    
    def _convert_annotation_file(self, json_file: Path, labels_dir: Path, images_dir: Path) -> None:
        """
        Convert single JSON annotation to YOLO format
        
        Args:
            json_file: Path to JSON annotation file
            labels_dir: Directory to save YOLO format labels
            images_dir: Directory containing images (to get dimensions)
        """
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Get image dimensions
            image_name = json_file.stem + ".jpg"
            image_path = images_dir / image_name
            
            if not image_path.exists():
                image_path = images_dir / (json_file.stem + ".png")
            
            if not image_path.exists():
                logger.warning(f"Image not found for {json_file}")
                return
            
            img = Image.open(image_path)
            img_width, img_height = img.size
            
            # Convert annotations
            yolo_annotations = []
            
            # MinneApple format: annotations might be in different formats
            # Handle both 'annotations' and direct object list
            annotations = data.get('annotations', data.get('objects', []))
            
            for obj in annotations:
                # Assuming bounding box format: [x, y, width, height] or similar
                if 'bbox' in obj:
                    bbox = obj['bbox']
                    x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
                    class_id = 0  # Apple class
                    
                elif 'x' in obj and 'y' in obj and 'w' in obj and 'h' in obj:
                    x, y, w, h = obj['x'], obj['y'], obj['w'], obj['h']
                    class_id = 0
                else:
                    continue
                
                # Convert to YOLO format (normalized center coordinates)
                center_x = (x + w / 2) / img_width
                center_y = (y + h / 2) / img_height
                width_norm = w / img_width
                height_norm = h / img_height
                
                # Clamp to valid range
                center_x = max(0, min(1, center_x))
                center_y = max(0, min(1, center_y))
                width_norm = max(0, min(1, width_norm))
                height_norm = max(0, min(1, height_norm))
                
                yolo_annotations.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width_norm:.6f} {height_norm:.6f}")
            
            # Save YOLO format annotations
            if yolo_annotations:
                label_path = labels_dir / (json_file.stem + ".txt")
                with open(label_path, 'w') as f:
                    f.write('\n'.join(yolo_annotations))
        
        except Exception as e:
            logger.warning(f"Failed to convert {json_file}: {str(e)}")
    
    def get_dataset_stats(self) -> Dict:
        """Get statistics about the dataset"""
        images_dir = self.processed_dir / "images"
        labels_dir = self.processed_dir / "labels"
        
        image_count = len(list(images_dir.glob("*.jpg"))) + len(list(images_dir.glob("*.png")))
        labeled_count = len(list(labels_dir.glob("*.txt")))
        
        # Count total annotations
        total_annotations = 0
        for label_file in labels_dir.glob("*.txt"):
            with open(label_file, 'r') as f:
                total_annotations += len(f.readlines())
        
        return {
            'total_images': image_count,
            'labeled_images': labeled_count,
            'total_annotations': total_annotations,
            'avg_objects_per_image': total_annotations / labeled_count if labeled_count > 0 else 0
        }


class BootstrapTrainer:
    """Train initial YOLO model using MinneApple dataset"""
    
    def __init__(self, config, minneapple_dataset: MinneAppleDataset):
        """
        Initialize bootstrap trainer
        
        Args:
            config: SystemConfig object
            minneapple_dataset: MinneAppleDataset instance
        """
        self.config = config
        self.dataset = minneapple_dataset
    
    def prepare_bootstrap_dataset(self) -> Path:
        """
        Prepare MinneApple dataset for YOLO training
        
        Returns:
            Path to dataset.yaml
        """
        from ml_pipeline.training import DatasetPreparer
        
        logger.info("Preparing bootstrap dataset...")
        
        images_dir = self.dataset.processed_dir / "images"
        labels_dir = self.dataset.processed_dir / "labels"
        
        # Split into train/val/test
        split_dirs = DatasetPreparer.split_dataset(
            images_dir=images_dir,
            annotations_dir=labels_dir,
            split_ratio={'train': 0.7, 'val': 0.15, 'test': 0.15},
            output_dir=self.dataset.processed_dir / "splits"
        )
        
        # Create dataset.yaml
        yaml_path = self.dataset.processed_dir / "dataset.yaml"
        import yaml
        
        yaml_content = {
            'path': str(self.dataset.processed_dir / "splits"),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': 1,  # Only apple class
            'names': {0: 'apple'}
        }
        
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f)
        
        logger.info(f"Dataset prepared: {yaml_path}")
        return yaml_path
    
    def train_bootstrap_model(self) -> Path:
        """
        Train initial YOLO model on MinneApple
        
        Returns:
            Path to trained model
        """
        from ultralytics import YOLO
        
        logger.info("Training bootstrap model on MinneApple...")
        
        # Prepare dataset
        dataset_yaml = self.prepare_bootstrap_dataset()
        
        # Load base model
        model = YOLO(f'{self.config.model.model_name}.pt')
        
        # Train
        results = model.train(
            data=str(dataset_yaml),
            epochs=50,
            imgsz=self.config.model.input_size,
            batch=16,
            device=self.config.training.device,
            patience=20,
            save=True,
            project=str(self.config.data.models_dir),
            name='bootstrap_run',
            seed=self.config.training.seed,
        )
        
        # Save trained model
        model_path = self.config.data.models_dir / "bootstrap_model.pt"
        model.save(str(model_path))
        
        logger.info(f"Bootstrap model saved: {model_path}")
        logger.info(f"Results: mAP50={results.box.map50:.4f}, mAP50-95={results.box.map:.4f}")
        
        return model_path


def bootstrap_with_minneapple(config, data_dir: Path) -> Path:
    """
    Complete bootstrap process: download MinneApple → train initial model
    
    Args:
        config: SystemConfig object
        data_dir: Base data directory
        
    Returns:
        Path to trained bootstrap model
    """
    logger.info("Starting MinneApple bootstrap process...")
    
    # Initialize MinneApple dataset handler
    minneapple = MinneAppleDataset(data_dir)
    
    # Download and extract
    logger.info("Step 1: Downloading MinneApple dataset...")
    zip_path = minneapple.download_dataset()
    
    logger.info("Step 2: Extracting dataset...")
    extract_path = minneapple.extract_dataset(zip_path)
    
    logger.info("Step 3: Converting to YOLO format...")
    minneapple.convert_to_yolo_format()
    
    # Print dataset stats
    stats = minneapple.get_dataset_stats()
    logger.info(f"Dataset stats: {stats}")
    
    # Train bootstrap model
    logger.info("Step 4: Training bootstrap model...")
    trainer = BootstrapTrainer(config, minneapple)
    model_path = trainer.train_bootstrap_model()
    
    logger.info(f"Bootstrap complete! Model ready at {model_path}")
    return model_path
