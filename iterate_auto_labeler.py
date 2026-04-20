#!/usr/bin/env python3
"""
Auto-Labeling Agent - Iterative Demonstration
Shows how the system automatically labels images with iterative improvements
"""

import sys
sys.path.insert(0, '.')

from ml_pipeline.auto_labeling import AutoLabelingEngine
from ml_pipeline.confidence_filter import ConfidenceFilter, ActiveLearner
from configs.config import SystemConfig
from pathlib import Path
import json
from ultralytics import YOLO

print('='*80)
print('🍎 AUTO-LABELING AGENT - ITERATION DEMO')
print('='*80)
print()

config = SystemConfig()

# Load model
print('📥 STEP 1: Loading YOLOv8 Model...')
model = YOLO('yolov8n.pt')
print('✓ Model loaded successfully')
print()

# Initialize components
auto_labeler = AutoLabelingEngine(model, config)
confidence_filter = ConfidenceFilter(config)

# Get images
image_files = list(config.data.images_unlabeled_dir.glob('*.jpg')) + \
              list(config.data.images_unlabeled_dir.glob('*.png'))

print(f'📊 STEP 2: Found {len(image_files)} images to label')
print(f'   Directory: {config.data.images_unlabeled_dir}')
print()

# Run auto-labeling
print(f'🤖 STEP 3: Auto-Labeling {len(image_files)} Images...')
annotations = auto_labeler.auto_label_batch(image_files)
total_predictions = sum(len(a.boxes) for a in annotations)
print(f'✓ Generated {total_predictions} predictions')
print()

# Filter predictions
print('🔍 STEP 4: Filtering by Confidence...')
filtered = confidence_filter.filter_annotations(annotations)
stats = confidence_filter.calculate_reduction_stats(filtered)

auto_accepted = stats.get('auto_accepted', 0)
auto_rejected = stats.get('auto_rejected', 0)
review_needed = stats.get('needs_review', 0)

print(f'  ✓ HIGH confidence (>0.80): {auto_accepted} predictions → AUTO-ACCEPT')
print(f'  ✗ LOW confidence (<0.40): {auto_rejected} predictions → AUTO-REJECT')
print(f'  ⚠️  MEDIUM confidence (0.40-0.80): {review_needed} predictions → NEEDS REVIEW')
print()

effort_reduction = stats.get('effort_reduction_pct', 0)
print(f'💡 EFFORT REDUCTION: {effort_reduction:.1f}%')
print(f'   {total_predictions} predictions → {review_needed} need review')
print()

# Active Learning
print('🧠 STEP 5: Active Learning (Cluster-Based Sampling)...')
if review_needed > 0:
    review_items = confidence_filter.get_review_items(filtered, limit=100)
    sampled = ActiveLearner.cluster_based_sampling(review_items, samples_per_cluster=1)
    print(f'  Clustered {review_needed} uncertain predictions')
    print(f'  Sampled {len(sampled)} representative items (1 per cluster)')
    additional_reduction = ((review_needed - len(sampled)) / total_predictions * 100) if total_predictions > 0 else 0
    combined_reduction = effort_reduction + additional_reduction
    print(f'  Additional reduction: {additional_reduction:.1f}%')
    print(f'  COMBINED reduction: {combined_reduction:.1f}%')
else:
    print('  No uncertain predictions to sample')
    print(f'  COMBINED reduction: {effort_reduction:.1f}%')
print()

print('='*80)
print('📈 ITERATION SUMMARY')
print('='*80)
print(f'Input images: {len(image_files)}')
print(f'Total predictions: {total_predictions}')
if total_predictions > 0:
    print(f'Auto-accepted: {auto_accepted} ({auto_accepted/total_predictions*100:.1f}%)')
    print(f'Auto-rejected: {auto_rejected} ({auto_rejected/total_predictions*100:.1f}%)')
    print(f'Need review: {review_needed} ({review_needed/total_predictions*100:.1f}%)')
print()
print(f'🎯 Effort Reduction: {effort_reduction:.1f}%')
if total_predictions > 0:
    hours_saved = int(total_predictions * 5 / 60)
    print(f'⏱️  Time saved: ~{hours_saved} hours vs 100% manual labeling')
print()
print('✅ System ready for iterative improvement!')
print('='*80)
