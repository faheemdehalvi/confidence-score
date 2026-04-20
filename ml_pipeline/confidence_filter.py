"""
Confidence filtering and active learning logic
"""
from typing import List, Dict, Tuple
from dataclasses import dataclass
import logging
from ml_pipeline.auto_labeling import ImageAnnotation, BoundingBox
from enum import Enum

logger = logging.getLogger(__name__)

class PredictionStatus(str, Enum):
    """Status of a prediction"""
    ACCEPTED = "accepted"  # High confidence, auto-accepted
    REJECTED = "rejected"  # Low confidence, auto-rejected
    REVIEW_NEEDED = "review_needed"  # Medium confidence, needs review
    REVIEWED = "reviewed"  # Human reviewed
    CORRECTED = "corrected"  # Human corrected

@dataclass
class FilteredPrediction:
    """A prediction with filtering status"""
    annotation: ImageAnnotation
    status: PredictionStatus
    reason: str  # Why it has this status
    priority_score: float  # For prioritizing review order (0-1, higher = more important)
    
class ConfidenceFilter:
    """Filters predictions based on confidence thresholds"""
    
    def __init__(self, config):
        """
        Initialize confidence filter
        
        Args:
            config: SystemConfig object with confidence thresholds
        """
        self.config = config
        
    def filter_annotations(self, annotations: List[ImageAnnotation]) -> Dict[str, List[FilteredPrediction]]:
        """
        Filter annotations into categories based on confidence
        
        Args:
            annotations: List of ImageAnnotation objects from auto-labeler
            
        Returns:
            Dictionary with keys: 'accepted', 'rejected', 'review_needed'
        """
        filtered = {
            'accepted': [],
            'rejected': [],
            'review_needed': []
        }
        
        for annotation in annotations:
            for box in annotation.boxes:
                # Determine status based on confidence
                if box.confidence >= self.config.confidence.high_confidence_threshold:
                    status = PredictionStatus.ACCEPTED
                    reason = f"High confidence: {box.confidence:.2%}"
                    category = 'accepted'
                    priority = 0.0
                    
                elif box.confidence <= self.config.confidence.low_confidence_threshold:
                    status = PredictionStatus.REJECTED
                    reason = f"Low confidence: {box.confidence:.2%}"
                    category = 'rejected'
                    priority = 0.0
                    
                else:
                    status = PredictionStatus.REVIEW_NEEDED
                    # Calculate priority: closer to middle = more uncertain = higher priority
                    mid_point = (self.config.confidence.review_threshold_min + 
                                self.config.confidence.review_threshold_max) / 2
                    distance_from_mid = abs(box.confidence - mid_point)
                    priority = 1.0 - (distance_from_mid / mid_point)
                    reason = f"Medium confidence: {box.confidence:.2%}"
                    category = 'review_needed'
                
                filtered_pred = FilteredPrediction(
                    annotation=annotation,
                    status=status,
                    reason=reason,
                    priority_score=priority
                )
                filtered[category].append(filtered_pred)
        
        # Sort review_needed by priority (highest uncertainty first)
        filtered['review_needed'].sort(key=lambda x: x.priority_score, reverse=True)
        
        # Log statistics
        self._log_statistics(filtered)
        
        return filtered
    
    def filter_boxes(self, annotation: ImageAnnotation) -> Tuple[List[BoundingBox], List[BoundingBox], List[BoundingBox]]:
        """
        Filter boxes within a single annotation
        
        Returns:
            Tuple of (accepted_boxes, rejected_boxes, review_boxes)
        """
        accepted = []
        rejected = []
        review = []
        
        for box in annotation.boxes:
            if box.confidence >= self.config.confidence.high_confidence_threshold:
                accepted.append(box)
            elif box.confidence <= self.config.confidence.low_confidence_threshold:
                rejected.append(box)
            else:
                review.append(box)
        
        return accepted, rejected, review
    
    def get_review_items(self, filtered: Dict[str, List[FilteredPrediction]], 
                        limit: int = 50) -> List[FilteredPrediction]:
        """
        Get top N items for review, prioritized by uncertainty
        
        Args:
            filtered: Output from filter_annotations
            limit: Maximum number of items to return
            
        Returns:
            List of FilteredPrediction objects sorted by priority
        """
        review_items = filtered['review_needed'][:limit]
        logger.info(f"Returning {len(review_items)} items for review (of {len(filtered['review_needed'])} total)")
        return review_items
    
    def calculate_reduction_stats(self, filtered: Dict[str, List[FilteredPrediction]]) -> Dict[str, float]:
        """
        Calculate how much human effort was reduced
        
        Returns:
            Dict with statistics about filtering effectiveness
        """
        total = sum(len(v) for v in filtered.values())
        accepted_count = len(filtered['accepted'])
        rejected_count = len(filtered['rejected'])
        review_count = len(filtered['review_needed'])
        
        if total == 0:
            return {}
        
        return {
            'total_predictions': total,
            'auto_accepted': accepted_count,
            'auto_rejected': rejected_count,
            'needs_review': review_count,
            'effort_reduction_pct': ((accepted_count + rejected_count) / total) * 100,
            'review_percentage': (review_count / total) * 100
        }
    
    @staticmethod
    def _log_statistics(filtered: Dict[str, List[FilteredPrediction]]) -> None:
        """Log filtering statistics"""
        stats = {
            'accepted': len(filtered['accepted']),
            'rejected': len(filtered['rejected']),
            'review_needed': len(filtered['review_needed']),
        }
        total = sum(stats.values())
        if total > 0:
            reduction = ((stats['accepted'] + stats['rejected']) / total) * 100
            logger.info(
                f"Filtering complete: "
                f"Accepted={stats['accepted']}, "
                f"Rejected={stats['rejected']}, "
                f"Review needed={stats['review_needed']}, "
                f"Effort reduction: {reduction:.1f}%"
            )

class ActiveLearner:
    """Advanced active learning strategies"""
    
    @staticmethod
    def cluster_based_sampling(filtered_predictions: List[FilteredPrediction], 
                              samples_per_cluster: int = 1) -> List[FilteredPrediction]:
        """
        Select representative samples from clusters to reduce review effort
        
        Args:
            filtered_predictions: Predictions to sample from
            samples_per_cluster: How many samples per cluster
            
        Returns:
            Reduced set of predictions representing each cluster
        """
        # Simple clustering by confidence score ranges
        if not filtered_predictions:
            return []
        
        # Group into 5 confidence clusters
        clusters = {i: [] for i in range(5)}
        for pred in filtered_predictions:
            # Get confidence from first box (simplified)
            if pred.annotation.boxes:
                conf = pred.annotation.boxes[0].confidence
                cluster_idx = int(conf * 5) if conf < 1.0 else 4
                clusters[cluster_idx].append(pred)
        
        # Sample from each cluster
        sampled = []
        for cluster_preds in clusters.values():
            sampled.extend(cluster_preds[:samples_per_cluster])
        
        logger.info(f"Cluster-based sampling: {len(filtered_predictions)} → {len(sampled)} predictions")
        return sampled
    
    @staticmethod
    def disagreement_detection(pred_model1, pred_model2, threshold: float = 0.3) -> List[int]:
        """
        Detect images where two models disagree (disagreement-based active learning)
        Would be used if you have multiple models
        """
        # Placeholder for ensemble disagreement detection
        pass
