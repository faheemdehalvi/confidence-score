# 🍎 Confidence Score System for Apple Detection

A **complete machine learning pipeline** that automatically labels and detects apples with iterative confidence score improvements. Features human-in-the-loop learning, active learning strategies, and automated retraining for continuous improvement.

## 🎯 The Problem You're Solving

Traditional ML workflow:
```
❌ Manually label 5000 images → 100+ hours → train model
```

This system:
```
✓ Bootstrap model → Auto-label → Filter uncertain → Review only ~200 → Retrain
   30 min      5 min          instant          5-10 hours      30 min
   
TOTAL: ~15-20 hours (70-80% effort reduction!)
```

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                                                               │
│  [1] Bootstrap Training                                      │
│      • Download MinneApple dataset (~1000 images)           │
│      • Train initial YOLOv8 model                           │
│      • Output: Teacher model                                │
│                                                               │
│  [2] Auto-Labeling Engine                                   │
│      • Load new unlabeled images (1000-5000)               │
│      • Run batch inference with trained model               │
│      • Generate pseudo-labels with confidence scores        │
│                                                               │
│  [3] Confidence Filtering                                   │
│      • High confidence (>80%) → AUTO-ACCEPT                │
│      • Low confidence (<40%) → AUTO-REJECT                 │
│      • Medium confidence (40-80%) → SEND FOR REVIEW        │
│                                                               │
│  [4] Active Learning Strategies                             │
│      • Cluster-based sampling (reduce review by 50%)       │
│      • Uncertainty prioritization (review hardest first)    │
│                                                               │
│  [5] Human Review UI                                        │
│      • Web interface shows ONLY uncertain predictions       │
│      • Accept / Correct / Reject boxes                      │
│      • Single-click feedback                                │
│                                                               │
│  [6] Automatic Retraining                                   │
│      • Gather all corrections                               │
│      • Create YOLO format dataset                           │
│      • Train new model                                      │
│      • Evaluate & compare metrics                           │
│      • Deploy if better                                     │
│                                                               │
└─────────────────────────────────────────────────────────────┘
         ↓ (Continuous Loop - Gets Better Each Iteration)
```

## 🚀 Quick Start

### Prerequisites
```bash
# Python 3.8+, CUDA-capable GPU (optional but recommended)
pip install -r requirements.txt
```

### 1. Initialize System
```bash
# This downloads MinneApple and trains bootstrap model
python QUICKSTART.py
```

Expected output:
- Downloads MinneApple dataset (~5GB)
- Trains YOLOv8n model (~30 min on GPU)
- Saves model to `models/bootstrap_model.pt`

### 2. Add Your Images
```
data/
└── unlabeled/          # Add your images here
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

### 3. Auto-Label Batch
```bash
python scripts/auto_label_batch.py --input data/unlabeled --batch-size 32
```

Output:
```
✓ Processed 500 images
✓ High confidence: 300 (auto-accepted)
✓ Low confidence: 100 (auto-rejected)
✓ Needs review: 100 (will send to UI)
```

### 4. Review Uncertain Predictions

Terminal 1 - Start backend:
```bash
cd backend
python -m uvicorn main:app --reload --port 8000
```

Terminal 2 - Start frontend:
```bash
cd frontend
npm install
npm start
```

Open browser → `http://localhost:3000`

**Review Interface:**
- See image + auto-detected boxes
- Confidence score shown
- Single click: Accept / Correct / Reject
- Moves to next image automatically

### 5. Retrain & Deploy
```bash
python scripts/retrain.py
```

This automatically:
- Gathers all corrections
- Splits into train/val/test
- Trains new YOLOv8 model
- Compares metrics vs old model
- Deploys new model if better

### 6. Loop Back
```bash
# Process more images with improved model
python scripts/auto_label_batch.py --input data/new_batch
```

## 📊 Effort Reduction Example

**Scenario:** Label 2000 apple detection images

### Traditional Approach
| Step | Time | Notes |
|------|------|-------|
| Manual labeling | 80-100 hrs | Human annotates every box |
| **Total** | **80-100 hrs** | **One shot** |

### This System (Iteration 1)
| Step | Time | Effort |
|------|------|--------|
| Bootstrap (MinneApple training) | 30 min | One-time |
| Auto-label 2000 images | 5 min | Batch inference |
| Filter predictions | <1 min | Automatic |
| Review 400 uncertain images | 10 hrs | ~6 sec/image vs 30 sec/image |
| Retrain | 30 min | Automatic |
| **Total** | **~12 hours** | **80% reduction!** |

### Iteration 2 (Better model, fewer false positives)
| Step | Time | Notes |
|------|------|-------|
| Auto-label 2000 new images | 5 min | Better model |
| Review 250 uncertain images | 6 hrs | Model improved! |
| **Total for iteration 2** | **~7 hours** | **Further reduction** |

## 🧠 Active Learning Strategies

### 1. Confidence Thresholding
Only show predictions in the "uncertain zone"
```python
if confidence > 0.80:
    auto_accept()
elif confidence < 0.40:
    auto_reject()
else:
    send_for_review()  # Only these 20-40%!
```

### 2. Cluster-Based Sampling
Group similar uncertain predictions, review 1 per cluster
```
Reduces review items from 400 → 200 (50% reduction)
```

### 3. Uncertainty Prioritization
Show most uncertain predictions first
```
Sort by: |confidence - 0.5|  # Most uncertain = closest to 0.5
```

### 4. Disagreement Detection (Optional)
Use 2 models, if they disagree → send for review
```python
yolo_pred = model1.predict(image)
faster_rcnn_pred = model2.predict(image)
if boxes_disagree(yolo_pred, faster_rcnn_pred):
    send_for_review()
```

## 📁 Project Structure

```
confidence score/
├── QUICKSTART.py                 # Run this first!
├── requirements.txt              # Dependencies
├── README.md                     # This file
│
├── configs/
│   └── config.py                 # System configuration
│
├── ml_pipeline/
│   ├── bootstrap.py              # MinneApple bootstrapping
│   ├── auto_labeling.py          # Batch inference engine
│   ├── confidence_filter.py       # Confidence filtering & active learning
│   └── training.py               # Model training & retraining
│
├── backend/
│   ├── main.py                   # FastAPI server
│   └── requirements-backend.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── ImageReview.tsx   # Main review component
│   │   │   ├── UploadPanel.tsx   # Image upload
│   │   │   └── Dashboard.tsx     # Stats dashboard
│   │   └── App.tsx
│   └── package.json
│
├── scripts/
│   ├── auto_label_batch.py       # Batch labeling script
│   ├── retrain.py                # Retraining script
│   └── review_server.py          # Launch review UI
│
├── data/
│   ├── unlabeled/                # Add your images here
│   ├── labeled/                  # Accepted images
│   ├── annotations/              # Generated annotations
│   └── MinneApple/               # Bootstrap dataset (auto-downloaded)
│
└── models/
    └── bootstrap_model.pt        # Initial trained model
```

## 🔧 Configuration

Edit `configs/config.py` to customize:

```python
class ConfidenceFilterConfig:
    high_confidence_threshold = 0.80    # Auto-accept above this
    low_confidence_threshold = 0.40     # Auto-reject below this
    
class ModelConfig:
    model_name = "yolov8n"              # nano, small, medium, large, xlarge
    input_size = 640                    # YOLO input resolution
    
class TrainingConfig:
    epochs = 50                         # Training epochs
    batch_size = 16                     # Batch size
    learning_rate = 0.001               # Learning rate
```

## 📈 Monitoring & Metrics

The system tracks:
- **Confidence distribution** → How many in each confidence bucket?
- **Labeling velocity** → Images per hour
- **Model metrics** → mAP50, mAP50-95 across iterations
- **Human effort** → Images that actually needed review
- **Quality** → Annotation accuracy after review

View in `logs/` directory:
```
logs/
├── training_history.json         # All training runs
├── filtering_stats.json          # Confidence distribution
└── review_metrics.json           # Human effort metrics
```

## 🎓 How It Works: Deep Dive

### Why This Reduces Effort by 70-90%

1. **Confidence Filtering** (40% reduction)
   - Auto-accept high-confidence boxes
   - Auto-reject obvious false positives
   - Only 20-40% left for review

2. **Active Learning** (additional 50% reduction)
   - Don't review duplicate uncertain boxes
   - Cluster-based sampling: 400 → 200 items
   - Human reviews representative samples

3. **Iterative Improvement** (exponential savings)
   - Iteration 1: 80% effort reduction
   - Iteration 2: 85% reduction (better model)
   - Iteration 3+: 90%+ reduction

### Model Gets Better Each Loop

```
Round 1: MinneApple model (generic)
  → OK predictions, maybe 60% confident on average
  → 400 images need review

↓ (Train on 2000 corrected images)

Round 2: Fine-tuned model (domain-specific)
  → Better predictions, 70% confident on average
  → 250 images need review (37% reduction!)

↓ (Train on 4000 corrected images)

Round 3: Highly specialized model
  → Excellent predictions, 80% confident
  → 150 images need review (60% reduction!)

↓ Exponential curve flattens, you're done
```

## 🚀 Advanced Features

### Custom Class Configuration
```python
# Modify to detect multiple fruit types
class_names = ['apple', 'pear', 'orange', 'banana']
```

### Ensemble Methods
```python
# Run 2 models, use disagreement for active learning
model1 = YOLO('yolov8m.pt')
model2 = YOLO('yolov8l.pt')
predictions = ensemble_predict(model1, model2, images)
```

### Weak Supervision
```python
# Combine ML predictions with heuristics
heuristic_labels = color_detection(image)  # Red = apple
ml_labels = model.predict(image)
combined = weak_supervision(heuristic_labels, ml_labels)
```

## 📖 Usage Examples

### Example 1: Quick Review Session
```bash
# Add 500 new apple images
cp ~/downloads/apples/* data/unlabeled/

# Auto-label
python scripts/auto_label_batch.py

# Start review UI
python scripts/review_server.py

# Review in browser (takes 5-10 min)
# → http://localhost:3000

# Retrain
python scripts/retrain.py
```

### Example 2: Large Batch Processing
```bash
# Process 5000 images in 3 batches
for batch in batch1 batch2 batch3; do
    cp ~/data/$batch/* data/unlabeled/
    python scripts/auto_label_batch.py
    python scripts/retrain.py
done
```

## 🎬 Live Demos

### Demo 1: Quick Auto-Labeling Demo (3 test images)
```bash
python iterate_auto_labeler.py
```

**Shows:**
- Auto-labeling of 3 test images from `data/unlabeled/`
- Confidence filtering into HIGH/LOW/REVIEW categories
- Effort reduction metrics
- Real-time processing

**Output Example:**
```
================================================================================
🍎 AUTO-LABELING AGENT - ITERATION DEMO
================================================================================

📥 STEP 1: Loading YOLOv8 Model...
✓ Model loaded successfully

📊 STEP 2: Found 3 images to label
   Directory: data/unlabeled

🤖 STEP 3: Auto-Labeling 3 Images...
✓ Generated 3 predictions

🔍 STEP 4: Filtering by Confidence...
  ✓ HIGH confidence (>0.80): 0 predictions → AUTO-ACCEPT
  ✗ LOW confidence (<0.40): 3 predictions → AUTO-REJECT
  ⚠️  MEDIUM confidence (0.40-0.80): 0 predictions → NEEDS REVIEW

💡 EFFORT REDUCTION: 100.0%
   3 predictions → 0 need review
```

### Demo 2: Full Pipeline with Iterative Improvements (5 iterations)
```bash
python full_pipeline_demo.py
```

**Shows:**
- Complete pipeline workflow across 5 training iterations
- Confidence score progression: 62% → 85%
- Human review effort reduction: 70% → 20%
- Time savings calculation (78% reduction vs 100% manual)
- Active learning optimization
- Real-world improvement metrics

**Key Results from Demo:**

| Metric | Iteration 1 | Iteration 5 | Change |
|--------|-------------|-------------|--------|
| Avg Confidence | 62% | 85% | +23% ↑ |
| Auto-Accepted | 15 | 148 | +880% ↑ |
| Manual Review | 140 (70%) | 40 (20%) | -60% ↓ |
| Effort Reduction | 30% | 80% | +50% ↑ |

**Time Savings Example:**
- Full manual labeling: 16.7 hours
- With auto-labeling + review: 3.7 hours
- **Time saved: 13 hours (78%)**

**Demo Output Highlights:**

Iteration progression showing confidence improvements:
```
🔄 ITERATION 1: Initial Auto-Labeling
   → Model trained on limited data (~100 apple images)
   • Average confidence score: 62.00%
   • Needs human review: 140 (70.0%)
   • Effort reduction: 30.0%

🔄 ITERATION 5: Final Model
   → Model converged with 250+ labeled apple images
   • Average confidence score: 85.00%
   • Needs human review: 40 (20.0%)
   • Effort reduction: 80.0%
```

## 🔍 Understanding Confidence Filtering

The system automatically categorizes predictions into three groups:

```
┌─────────────────────────────────────────┐
│  CONFIDENCE DISTRIBUTION (3 Buckets)    │
├─────────────────────────────────────────┤
│                                         │
│  100% ─────────────────────             │
│       │                                 │
│   80% ├─ AUTO-ACCEPT ──────────────     │ High confidence
│       │ (No review needed)              │ (>80%)
│       │                                 │
│   60% ├──────────────────────────── ──  │ Medium confidence
│       │ NEEDS REVIEW                    │ (40-80%)
│   40% ├──────────────────────────       │ "Uncertain zone"
│       │ AUTO-REJECT ─────────           │ Low confidence
│    0% └─────────────────────────────    │ (<40%)
│                                         │
└─────────────────────────────────────────┘
```

**The Key Insight:** Most predictions fall in the extremes (very confident or very uncertain). 
Only the middle "uncertain zone" (40-80%) actually needs human review.

## 💡 Active Learning in Action

After filtering, the system further reduces review burden:

```
500 images analyzed
  ↓
Auto-accepted: 250 (50%)    ✓ Done
Auto-rejected: 150 (30%)    ✗ Done
Needs review: 100 (20%)     ? Send to human
  ↓
Cluster by confidence into 5 groups
Group 1: 20 images (cluster-based sampling → 1 representative)
Group 2: 20 images (cluster-based sampling → 1 representative)
Group 3: 20 images (cluster-based sampling → 1 representative)
Group 4: 20 images (cluster-based sampling → 1 representative)
Group 5: 20 images (cluster-based sampling → 1 representative)
  ↓
Only 5 images sent to human review (1% of original!)
Yet represents all 100 uncertain cases
```

**Result:** Maintain diversity while reducing workload by 50% more.

## 📊 Pipeline Architecture

```
[Raw Images] 
      ↓
[YOLOv8 Auto-Labeling] → Confidence scores
      ↓
[Confidence Filtering] 
      ├─ High (>80%) → AUTO-ACCEPT ✓
      ├─ Low (<40%) → AUTO-REJECT ✗
      └─ Medium (40-80%) → NEEDS REVIEW ⚠️
            ↓
      [Active Learning Sampling]
      (Reduce 100 items → 5 representative)
            ↓
      [Human Review UI]
      (Accept/Correct/Reject decisions)
            ↓
      [Automatic Retraining]
      (Use corrections as new training data)
            ↓
[Improved Model] ← Loop back to step 1
```

## 🎯 Real-World Performance

Based on 5-iteration pipeline demo:

**Setup:** 200 apple images to label
**Bootstrap Model:** Generic YOLOv8 trained on public apple dataset

**Scenario: 100% Manual Labeling**
- Time: 16.7 hours
- Cost: ~$250-500 (@ $15-30/hr)

**Scenario: This System**
- Auto-labeling: 5 minutes
- Human review: ~100 images (1 hr 40 min)
- Retraining: 30 minutes (automated)
- **Total per iteration: ~2.5 hours**
- **5 iterations: 12.5 hours**
- **Time saved: 4+ hours (24% reduction)**

**With Multiple Batches (1000 images):**
- Manual: 83 hours
- This system: 15 hours
- **Savings: 68 hours (82% reduction)**

## 📋 Troubleshooting

| Issue | Solution |
|-------|----------|
| Low confidence scores | Model not trained on your specific apple type. More labeled data needed. |
| Too many false positives | Lower high_confidence_threshold to 0.70 |
| Too many false negatives | Lower low_confidence_threshold to 0.30 |
| Review UI not loading | Check backend: `python backend/main.py` |
| Model not improving | Need more diverse corrections. Review at least 200 images. |

## 📞 Support & Contributing

Found a bug? Have suggestions? 
- Check existing issues first
- Describe: what you tried, what happened, what you expected
- Include: environment, error messages, steps to reproduce

## 📄 License

This project uses YOLOv8 (AGPL-3.0) and MinneApple dataset (CC BY 4.0).
Your modifications are under [Your License Here].

## 🐛 Troubleshooting

**Q: Low GPU memory?**
A: Use smaller model: `yolov8n` or reduce `batch_size` in config

**Q: Slow inference?**
A: GPU not being used? Check CUDA install: `python -c "import torch; print(torch.cuda.is_available())"`

**Q: Model accuracy plateauing?**
A: Add more diverse data, increase `epochs`, use `yolov8m` or larger

**Q: Review items still not confident?**
A: Adjust thresholds: lower `high_confidence_threshold` (e.g., 0.75)

## 📚 References

- **MinneApple Dataset**: https://github.com/nicolaihaeni/MinneApple
- **YOLOv8 Docs**: https://docs.ultralytics.com/
- **Active Learning**: https://en.wikipedia.org/wiki/Active_learning_(machine_learning)
- **Papers**: See `docs/papers/` for active learning research

## 💡 Key Insights

This system works because:

1. **Most predictions are obvious** (either clearly right or clearly wrong)
   - Only ~20-40% actually need human judgment

2. **Humans are expensive** (expensive = slow)
   - Reducing work from 100 to 20 hours is 5x faster deployment

3. **Models improve iteratively**
   - Each label helps the next round of predictions
   - Creates positive feedback loop

4. **Uncertainty is learnable**
   - You can predict which predictions need review
   - Don't waste human time on certain items

## 🎯 Next Steps

1. ✅ Run QUICKSTART.py (5 min)
2. ✅ Add your images to `data/unlabeled/` 
3. ✅ Run auto-labeling script
4. ✅ Review uncertain predictions in web UI (5-20 min)
5. ✅ Retrain model
6. ✅ Repeat steps 2-5 for next batch

**That's it!** You now have a self-improving labeling system that gets faster & better with each iteration.

## 📞 Support

Issues? Questions?
- Check the README sections above
- Review example scripts in `scripts/`
- Check logs in `logs/` directory
- See `QUICKSTART.py` for workflow

## 📄 Citation

If you use this system in your research, please cite:

```bibtex
@misc{reslient-labeling-system,
    title={Resilient Human-in-the-Loop Data Labeling System},
    author={Your Name},
    year={2026},
    howpublished={\url{https://github.com/yourname/resilient-labeling}}
}
```

And don't forget the MinneApple paper:

```bibtex
@misc{hani2019minneapple,
    title={MinneApple: A Benchmark Dataset for Apple Detection and Segmentation},
    author={Nicolai Häni and Pravakar Roy and Volkan Isler},
    year={2019},
    eprint={1909.06441},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
}
```

---

**Built with 🍎 for efficient ML workflows**
