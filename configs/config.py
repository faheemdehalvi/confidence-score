"""Configuration for the labeling system"""
from pathlib import Path
from dataclasses import dataclass
from typing import List

@dataclass
class ModelConfig:
    """YOLO Model configuration"""
    model_name: str = "yolov8n"  # nano model for fast iteration
    input_size: int = 640
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    
@dataclass
class ConfidenceFilterConfig:
    """Confidence filtering thresholds"""
    high_confidence_threshold: float = 0.80  # Auto-accept these
    low_confidence_threshold: float = 0.40   # Auto-reject these
    review_threshold_min: float = 0.40       # Send these for review
    review_threshold_max: float = 0.80
    
@dataclass
class DataConfig:
    """Data paths and configuration"""
    base_dir: Path = Path(__file__).parent.parent
    data_dir: Path = base_dir / "data"
    models_dir: Path = base_dir / "models"
    annotations_dir: Path = data_dir / "annotations"
    images_unlabeled_dir: Path = data_dir / "unlabeled"
    images_labeled_dir: Path = data_dir / "labeled"
    pending_review_dir: Path = data_dir / "pending_review"
    
    def __post_init__(self):
        """Create directories if they don't exist"""
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        self.images_unlabeled_dir.mkdir(parents=True, exist_ok=True)
        self.images_labeled_dir.mkdir(parents=True, exist_ok=True)
        self.pending_review_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

@dataclass 
class TrainingConfig:
    """Training parameters"""
    epochs: int = 50
    batch_size: int = 16
    learning_rate: float = 0.001
    patience: int = 20  # Early stopping patience
    device: str = "0"  # GPU device index
    seed: int = 42

class SystemConfig:
    """Master config for the entire system"""
    model = ModelConfig()
    confidence = ConfidenceFilterConfig()
    data = DataConfig()
    training = TrainingConfig()
