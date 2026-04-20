"""
FastAPI backend for the labeling system
"""
import logging
from pathlib import Path
from typing import List, Dict, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
from datetime import datetime
import sys

# Add parent directory to path to import configs and ml_pipeline
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.config import SystemConfig
from ml_pipeline.auto_labeling import AutoLabelingEngine, ImageAnnotation
from ml_pipeline.confidence_filter import ConfidenceFilter, PredictionStatus
from ml_pipeline.training import ModelTrainer, DatasetPreparer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize config
config = SystemConfig()

# Initialize FastAPI app
app = FastAPI(
    title="Resilient Data Labeling System",
    description="Human-in-the-loop auto-labeling with active learning",
    version="1.0.0"
)

# Add CORS middleware for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
model = None
auto_labeler = None
confidence_filter = None
pending_reviews = {}
training_history = []

# ============== Pydantic Models ==============

class BoundingBoxResponse(BaseModel):
    """Bounding box response model"""
    x: float
    y: float
    width: float
    height: float
    confidence: float
    class_id: int
    class_name: str

class AnnotationResponse(BaseModel):
    """Annotation response model"""
    image_path: str
    image_size: tuple
    boxes: List[BoundingBoxResponse]
    model_version: str

class ReviewItem(BaseModel):
    """Item for user review"""
    image_id: str
    image_path: str
    image_url: str
    boxes: List[BoundingBoxResponse]
    priority_score: float
    confidence_range: str  # "high", "medium", "low"
    average_confidence: float

class ReviewFeedback(BaseModel):
    """User feedback on a review item"""
    image_id: str
    image_path: str
    box_confirmations: List[Dict]  # [{\"box_id\": int, \"confirmed\": bool, \"corrected\": {...}}]
    action: str  # \"accept\", \"reject\", \"correct\", \"skip\"
    notes: Optional[str] = None

class SystemStats(BaseModel):
    """System statistics"""
    total_images: int
    auto_accepted: int
    auto_rejected: int
    pending_review: int
    model_version: str
    effort_reduction_pct: float

# ============== API Endpoints ==============

@app.on_event("startup")
async def startup_event():
    """Initialize models and components on startup"""
    global model, auto_labeler, confidence_filter
    
    logger.info("Initializing labeling system...")
    
    try:
        # Load YOLO model
        from ultralytics import YOLO
        model_path = config.data.models_dir / "yolov8n.pt"
        
        if not model_path.exists():
            logger.info("Downloading YOLOv8n model...")
            model = YOLO('yolov8n.pt')
            model.save(str(model_path))
        else:
            model = YOLO(str(model_path))
        
        auto_labeler = AutoLabelingEngine(model, config)
        confidence_filter = ConfidenceFilter(config)
        
        logger.info("System initialized successfully")
    except Exception as e:
        logger.error(f"Initialization error: {str(e)}")
        raise

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/register-images")
async def register_images(image_paths: List[str]):
    """Register image paths for auto-labeling"""
    uploaded_paths = []
    errors = []
    
    for path in image_paths:
        try:
            p = Path(path)
            if p.exists():
                uploaded_paths.append(path)
                logger.info(f"Registered image: {path}")
            else:
                errors.append(f"{path}: File not found")
        except Exception as e:
            errors.append(f"{path}: {str(e)}")
    
    return {
        "uploaded_count": len(uploaded_paths),
        "uploaded_paths": uploaded_paths,
        "errors": errors
    }

@app.post("/upload-images")
async def upload_images(paths: List[str]):
    """Register images for auto-labeling"""
    return await register_images(paths)

@app.post("/auto-label")
async def auto_label(background_tasks: BackgroundTasks):
    """
    Run auto-labeling on uploaded images
    
    Returns:
        Job ID for tracking progress
    """
    global pending_reviews
    
    if not auto_labeler:
        raise HTTPException(status_code=500, detail="Auto-labeler not initialized")
    
    # Get all unlabeled images
    image_files = list(config.data.images_unlabeled_dir.glob('*.jpg')) + \
                  list(config.data.images_unlabeled_dir.glob('*.png'))
    
    if not image_files:
        raise HTTPException(status_code=400, detail="No images found to label")
    
    logger.info(f"Starting auto-labeling of {len(image_files)} images")
    
    # Run auto-labeling
    annotations = auto_labeler.auto_label_batch(image_files)
    
    # Save annotations
    auto_labeler.save_annotations(annotations, config.data.annotations_dir)
    
    # Filter by confidence
    filtered = confidence_filter.filter_annotations(annotations)
    
    # Store filtered results
    job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    pending_reviews[job_id] = {
        'filtered': filtered,
        'annotations': annotations,
        'timestamp': datetime.now().isoformat()
    }
    
    stats = confidence_filter.calculate_reduction_stats(filtered)
    
    return {
        "job_id": job_id,
        "images_processed": len(annotations),
        "statistics": stats
    }

@app.get("/review-items")
async def get_review_items(job_id: str, category: str = "all", limit: int = 50):
    """
    Get items that need human review, grouped by confidence
    
    Args:
        job_id: Job ID from auto-label endpoint
        category: "high", "medium", "low", or "all"
        limit: Maximum number of items to return
        
    Returns:
        List of ReviewItem objects categorized by confidence
    """
    if job_id not in pending_reviews:
        raise HTTPException(status_code=404, detail="Job not found")
    
    filtered = pending_reviews[job_id]['filtered']
    annotations = pending_reviews[job_id]['annotations']
    
    items_by_category = {"high": [], "medium": [], "low": []}
    
    # Categorize all annotations by confidence
    for annotation in annotations:
        if not annotation.boxes:
            continue
            
        avg_conf = sum(b.confidence for b in annotation.boxes) / len(annotation.boxes)
        
        # Determine category
        if avg_conf >= 0.75:
            conf_category = "high"
        elif avg_conf >= 0.45:
            conf_category = "medium"
        else:
            conf_category = "low"
        
        boxes = [
            BoundingBoxResponse(
                x=box.x,
                y=box.y,
                width=box.width,
                height=box.height,
                confidence=box.confidence,
                class_id=box.class_id,
                class_name=box.class_name
            )
            for box in annotation.boxes
        ]
        
        image_id = f"img_{len(items_by_category[conf_category])}"
        
        item = ReviewItem(
            image_id=image_id,
            image_path=str(annotation.image_path),
            image_url=f"/images/{annotation.image_path.name}",
            boxes=boxes,
            priority_score=1 - avg_conf,
            confidence_range=conf_category,
            average_confidence=avg_conf
        )
        
        items_by_category[conf_category].append(item)
    
    # Return requested category
    if category == "all":
        result = {
            "high": items_by_category["high"][:limit],
            "medium": items_by_category["medium"][:limit],
            "low": items_by_category["low"][:limit],
            "stats": {
                "high_count": len(items_by_category["high"]),
                "medium_count": len(items_by_category["medium"]),
                "low_count": len(items_by_category["low"]),
            }
        }
    else:
        result = {
            category: items_by_category.get(category, [])[:limit],
            "stats": {
                "count": len(items_by_category.get(category, []))
            }
        }
    
    return result

@app.post("/confirm-boxes")
async def confirm_boxes(feedback: ReviewFeedback):
    """
    Submit box confirmations and corrections
    
    Args:
        feedback: Box confirmation data
        
    Returns:
        Confirmation status
    """
    logger.info(f"Received box confirmations for: {feedback.image_path}")
    
    # Save feedback
    feedback_dir = config.data.pending_review_dir / "feedback"
    feedback_dir.mkdir(parents=True, exist_ok=True)
    
    image_stem = Path(feedback.image_path).stem
    feedback_path = feedback_dir / f"{image_stem}_feedback.json"
    
    feedback_data = {
        "image_path": feedback.image_path,
        "box_confirmations": feedback.box_confirmations,
        "action": feedback.action,
        "notes": feedback.notes,
        "timestamp": datetime.now().isoformat()
    }
    
    with open(feedback_path, 'w') as f:
        json.dump(feedback_data, f, indent=2)
    
    logger.info(f"Saved feedback to: {feedback_path}")
    
    return {
        "status": "success",
        "image_id": feedback.image_id,
        "action": feedback.action,
        "boxes_processed": len(feedback.box_confirmations)
    }

@app.get("/statistics")
async def get_statistics() -> SystemStats:
    """Get system statistics"""
    total_labeled = len(list(config.data.images_labeled_dir.glob('*')))
    total_unlabeled = len(list(config.data.images_unlabeled_dir.glob('*')))
    total_pending = len(list(config.data.pending_review_dir.glob('*')))
    
    return SystemStats(
        total_images=total_labeled + total_unlabeled,
        auto_accepted=0,  # Would be calculated from filtered results
        auto_rejected=0,
        pending_review=total_pending,
        model_version="yolov8n-1.0.0",
        effort_reduction_pct=0.0
    )

@app.post("/train-model")
async def train_model():
    """
    Trigger model retraining with corrected labels
    
    Returns:
        Training status
    """
    logger.info("Starting model retraining...")
    
    # In production, this would:
    # 1. Gather all accepted/corrected annotations
    # 2. Create YOLO dataset format
    # 3. Split into train/val/test
    # 4. Train new model
    # 5. Evaluate metrics
    # 6. Replace old model if metrics improved
    
    return {
        "status": "training_initiated",
        "timestamp": datetime.now().isoformat(),
        "estimated_time_minutes": 30
    }

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Resilient Data Labeling System API",
        "docs": "/docs",
        "version": "1.0.0"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
