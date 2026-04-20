"""
Auto-labeling engine using YOLO for batch inference
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)

@dataclass
class BoundingBox:
    """Represents a predicted bounding box"""
    x: float
    y: float
    width: float
    height: float
    confidence: float
    class_id: int
    class_name: str
    
    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class ImageAnnotation:
    """Annotation for a single image"""
    image_path: str
    image_size: Tuple[int, int]
    boxes: List[BoundingBox]
    model_version: str
    timestamp: str
    
    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "image_size": self.image_size,
            "boxes": [box.to_dict() for box in self.boxes],
            "model_version": self.model_version,
            "timestamp": self.timestamp
        }

class AutoLabelingEngine:
    """Handles batch auto-labeling of images"""
    
    def __init__(self, model, config):
        """
        Initialize auto-labeling engine
        
        Args:
            model: YOLOv8 model instance
            config: SystemConfig object
        """
        self.model = model
        self.config = config
        self.model_version = "1.0.0"  # Track model versions for traceability
        
    def auto_label_batch(self, image_paths: List[Path]) -> List[ImageAnnotation]:
        """
        Auto-label a batch of images
        
        Args:
            image_paths: List of paths to images to label
            
        Returns:
            List of ImageAnnotation objects
        """
        annotations = []
        
        for image_path in image_paths:
            if not image_path.exists():
                logger.warning(f"Image not found: {image_path}")
                continue
                
            try:
                # Run YOLO inference
                results = self.model.predict(
                    str(image_path),
                    conf=self.config.model.conf_threshold,
                    iou=self.config.model.iou_threshold,
                    verbose=False
                )
                
                result = results[0]
                boxes = self._extract_boxes(result)
                
                # Get image dimensions
                image_size = (result.orig_shape[1], result.orig_shape[0])
                
                annotation = ImageAnnotation(
                    image_path=str(image_path),
                    image_size=image_size,
                    boxes=boxes,
                    model_version=self.model_version,
                    timestamp=self._get_timestamp()
                )
                
                annotations.append(annotation)
                logger.info(f"Labeled {image_path.name}: {len(boxes)} objects detected")
                
            except Exception as e:
                logger.error(f"Error labeling {image_path}: {str(e)}")
                continue
                
        return annotations
    
    def _extract_boxes(self, yolo_result) -> List[BoundingBox]:
        """Extract bounding boxes from YOLO result"""
        boxes = []
        
        if yolo_result.boxes is None or len(yolo_result.boxes) == 0:
            return boxes
            
        for box in yolo_result.boxes:
            # Get coordinates in YOLO format (center x, center y, width, height)
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = xyxy
            
            # Convert to (x, y, width, height) format
            x = (x1 + x2) / 2
            y = (y1 + y2) / 2
            width = x2 - x1
            height = y2 - y1
            
            confidence = float(box.conf[0].cpu().numpy())
            class_id = int(box.cls[0].cpu().numpy())
            class_name = self.model.names[class_id]
            
            bbox = BoundingBox(
                x=float(x),
                y=float(y),
                width=float(width),
                height=float(height),
                confidence=confidence,
                class_id=class_id,
                class_name=class_name
            )
            boxes.append(bbox)
            
        return boxes
    
    def save_annotations(self, annotations: List[ImageAnnotation], output_dir: Path) -> None:
        """
        Save annotations as JSON files
        
        Args:
            annotations: List of ImageAnnotation objects
            output_dir: Directory to save annotation JSON files
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for annotation in annotations:
            # Create filename based on image filename
            image_name = Path(annotation.image_path).stem
            annotation_path = output_dir / f"{image_name}.json"
            
            with open(annotation_path, 'w') as f:
                json.dump(annotation.to_dict(), f, indent=2)
                
            logger.info(f"Saved annotation: {annotation_path}")
    
    @staticmethod
    def _get_timestamp() -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    @staticmethod
    def load_annotations(annotation_dir: Path) -> Dict[str, ImageAnnotation]:
        """
        Load annotations from JSON files
        
        Args:
            annotation_dir: Directory containing annotation JSON files
            
        Returns:
            Dictionary mapping image paths to annotations
        """
        annotations = {}
        
        for annotation_path in annotation_dir.glob("*.json"):
            with open(annotation_path, 'r') as f:
                data = json.load(f)
                
            boxes = [BoundingBox(**box) for box in data['boxes']]
            annotation = ImageAnnotation(
                image_path=data['image_path'],
                image_size=tuple(data['image_size']),
                boxes=boxes,
                model_version=data['model_version'],
                timestamp=data['timestamp']
            )
            annotations[data['image_path']] = annotation
            
        return annotations
