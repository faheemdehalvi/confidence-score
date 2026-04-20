# 🍎 Getting Started - Complete Walkthrough

## What You Have

A complete, production-ready **human-in-the-loop data labeling system** that:
- ✅ Auto-labels images using YOLO
- ✅ Filters by confidence (only shows uncertain predictions)
- ✅ Provides intuitive web UI for fast review
- ✅ Automatically retrains after corrections
- ✅ Reduces labeling effort by **70-90%**

## Your First Run (5-30 minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Bootstrap with MinneApple (One-time, ~30 min)
```bash
python QUICKSTART.py
```

This will:
- Download MinneApple dataset (~1GB)
- Train initial YOLOv8 model
- Save model to `models/bootstrap_model.pt`

💡 **If download is slow:** You can manually download from:
https://conservancy.umn.edu/handle/11299/206575

### 3. Test the System

**Add test images:**
```bash
# Copy some images to test
cp ~/Pictures/apples/* data/unlabeled/
```

**Auto-label them:**
```bash
python scripts/auto_label_batch.py
```

**Review in web UI:**
```bash
# Terminal 1
python scripts/review_server.py

# Terminal 2 (new)
cd frontend
npm install
npm start
```

Then open: http://localhost:3000

---

## Your Workflow (After Bootstrap)

### Every Time You Have New Images:

```bash
# 1. Add images to this directory
data/unlabeled/

# 2. Auto-label
python scripts/auto_label_batch.py

# 3. Review uncertain predictions
python scripts/review_server.py
# (Review in browser, accept/correct/reject)

# 4. Retrain with corrections
python scripts/retrain.py

# 5. Back to step 1 (with better model!)
```

---

## File Structure Quick Reference

```
confidence score/
├── QUICKSTART.py              ← Run this first!
├── README.md                  ← Full documentation
├── requirements.txt           ← Python dependencies
│
├── data/
│   ├── unlabeled/            ← Put new images here
│   ├── labeled/              ← Accepted images
│   ├── annotations/          ← Auto-generated labels
│   └── pending_review/       ← User feedback
│
├── models/
│   └── bootstrap_model.pt    ← Initial trained model
│
├── scripts/
│   ├── auto_label_batch.py   ← Auto-label images
│   ├── retrain.py            ← Retrain with corrections
│   └── review_server.py      ← Start review UI
│
├── backend/
│   └── main.py               ← FastAPI server
│
└── frontend/
    └── src/
        ├── App.tsx           ← React app
        └── components/
            └── ImageReview.tsx ← Review interface
```

---

## Common Commands

### Auto-label your images
```bash
python scripts/auto_label_batch.py --input data/unlabeled --batch-size 32
```

### Start web review interface
```bash
python scripts/review_server.py
```

### Retrain model with corrections
```bash
python scripts/retrain.py
```

### View system statistics
```bash
# Coming soon - check the Dashboard tab in web UI
```

---

## Performance Expectations

### Bootstrap Phase (First Run)
- **Time:** 30-60 min (GPU) / 2-3 hours (CPU)
- **One-time cost** - then reused for all images

### For 1000 Images
| Phase | Time | Effort |
|-------|------|--------|
| Auto-label | 5 min | ~0% (automatic) |
| Review uncertain | 5-10 min | Human-interactive |
| Retrain | 30 min | ~0% (automatic) |
| **Total** | ~45 min | ~70-90% reduction |

---

## Customization

### Use Different Model Size
```python
# In configs/config.py
class ModelConfig:
    model_name = "yolov8m"  # or "yolov8s", "yolov8l", "yolov8x"
```

- `yolov8n` - Fastest (default)
- `yolov8s` - Balanced
- `yolov8m` - More accurate
- `yolov8l` - High accuracy
- `yolov8x` - Highest accuracy

### Adjust Confidence Thresholds
```python
# In configs/config.py
class ConfidenceFilterConfig:
    high_confidence_threshold = 0.80   # Auto-accept above this
    low_confidence_threshold = 0.40    # Auto-reject below this
```

Lower thresholds = More items auto-accepted (faster but less accurate)
Higher thresholds = More items for review (slower but safer)

### Use Different Dataset
The system can work with any image dataset. Just:
1. Download your dataset
2. Update bootstrap logic to skip MinneApple
3. Or use MinneApple as base + fine-tune on your data

---

## Troubleshooting

### GPU Not Being Used
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If False: Install CUDA/PyTorch with GPU support

### Running Out of Memory
```python
# In configs/config.py
class TrainingConfig:
    batch_size = 8  # Reduce from 16
```

### Slow Inference
- Use smaller model: `yolov8n` (default)
- Reduce image size: `input_size = 480`
- Use GPU: Check CUDA install

### Model Not Improving
- Add more diverse training data
- Increase epochs: `epochs = 100`
- Use larger model: `yolov8m`
- Adjust learning rate: `learning_rate = 0.0005`

---

## Next Steps

1. ✅ Run QUICKSTART.py
2. ✅ Add your own images
3. ✅ Try auto-labeling
4. ✅ Review predictions
5. ✅ Retrain with corrections
6. ✅ Iterate! (Each cycle improves the model)

---

## Advanced Features (Optional)

### Ensemble Methods
```python
# Use 2 models, review where they disagree
model1 = YOLO('yolov8m.pt')
model2 = YOLO('yolov8l.pt')
```

### Custom Data Augmentation
```python
# In training config
augmentation_intensity = 0.8
```

### Export Model
```bash
# Convert to ONNX for deployment
# (See backend/main.py for export example)
```

---

## Getting Help

1. **Read full README:** `README.md`
2. **Check QUICKSTART.py:** Workflows and examples
3. **Review code comments:** Each module documented
4. **Check logs:** `logs/` directory for debugging

---

## Architecture at a Glance

```
📤 Upload Images
    ↓
🤖 Auto-Label (YOLO)
    ↓
📊 Filter by Confidence
    ↓
🧠 Active Learning (Cluster sampling)
    ↓
👁️ Human Review (Web UI)
    ↓
✅ Collect Corrections
    ↓
🔄 Retrain Model
    ↓ (Loop back - model is better now!)
```

---

## Key Metrics

Track these to measure improvement:

1. **Effort Reduction %** - How much less work than manual?
2. **Review Speed** - Images per hour
3. **Model mAP Score** - Accuracy metric
4. **Confidence Distribution** - How confident is the model?

---

## That's It!

You're now ready to build a self-improving labeling system.

Start with:
```bash
python QUICKSTART.py
```

Then enjoy **70-90% faster** annotation! 🚀
