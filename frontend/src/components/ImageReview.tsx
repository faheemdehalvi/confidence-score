// ImageReview.tsx - Main component for reviewing and correcting annotations
import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './ImageReview.css';

interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
  confidence: number;
  class_id: number;
  class_name: string;
}

interface ReviewItem {
  image_path: string;
  boxes: Box[];
  priority_score: number;
  confidence_range: string;
}

interface ImageReviewProps {
  jobId: string;
}

export const ImageReview: React.FC<ImageReviewProps> = ({ jobId }) => {
  const [items, setItems] = useState<ReviewItem[]>([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [loading, setLoading] = useState(true);
  const [feedback, setFeedback] = useState<string>('');
  const apiBaseUrl = process.env.REACT_APP_API_URL || 'http://localhost:8000';

  useEffect(() => {
    loadReviewItems();
  }, [jobId]);

  const loadReviewItems = async () => {
    try {
      setLoading(true);
      const response = await axios.get(`${apiBaseUrl}/review-items`, {
        params: { job_id: jobId, limit: 50 }
      });
      setItems(response.data.items);
    } catch (error) {
      console.error('Failed to load review items:', error);
    } finally {
      setLoading(false);
    }
  };

  const submitFeedback = async (action: 'accept' | 'reject' | 'correct') => {
    if (currentIndex >= items.length) return;

    const currentItem = items[currentIndex];
    
    try {
      await axios.post(`${apiBaseUrl}/submit-review`, {
        image_path: currentItem.image_path,
        action: action,
        corrections: {}
      });
      
      setFeedback(`✓ ${action} submitted`);
      setTimeout(() => {
        moveToNext();
        setFeedback('');
      }, 500);
    } catch (error) {
      console.error('Failed to submit feedback:', error);
      setFeedback('✗ Error submitting feedback');
    }
  };

  const moveToNext = () => {
    if (currentIndex < items.length - 1) {
      setCurrentIndex(currentIndex + 1);
    }
  };

  const moveToPrevious = () => {
    if (currentIndex > 0) {
      setCurrentIndex(currentIndex - 1);
    }
  };

  if (loading) {
    return <div className="review-container"><p>Loading review items...</p></div>;
  }

  if (items.length === 0) {
    return (
      <div className="review-container">
        <div className="empty-review">
          <h3>🎉 No items to review!</h3>
          <p>
            All predictions have been automatically processed:
          </p>
          <ul>
            <li>✓ High confidence predictions were auto-accepted</li>
            <li>✗ Low confidence predictions were auto-rejected</li>
            <li>No uncertain predictions need manual review</li>
          </ul>
          <p style={{ marginTop: '20px', color: '#666' }}>
            This means the system is working very efficiently! 
            You can upload more images or go to the Dashboard to see statistics.
          </p>
        </div>
      </div>
    );
  }

  const currentItem = items[currentIndex];
  const progress = ((currentIndex + 1) / items.length) * 100;

  return (
    <div className="review-container">
      <div className="progress-bar">
        <div className="progress-fill" style={{ width: `${progress}%` }}>
          {Math.round(progress)}%
        </div>
      </div>

      <div className="review-content">
        <div className="image-section">
          <h3>Image {currentIndex + 1} of {items.length}</h3>
          <div className="image-wrapper">
            <img 
              src={currentItem.image_path} 
              alt="Review item"
              className="review-image"
            />
            <svg className="boxes-overlay" width="100%" height="100%">
              {currentItem.boxes.map((box, idx) => (
                <g key={idx}>
                  <rect
                    x={box.x - box.width / 2}
                    y={box.y - box.height / 2}
                    width={box.width}
                    height={box.height}
                    fill="none"
                    stroke="cyan"
                    strokeWidth="2"
                  />
                  <text
                    x={box.x - box.width / 2}
                    y={box.y - box.height / 2 - 5}
                    fill="cyan"
                    fontSize="12"
                  >
                    {box.class_name} ({(box.confidence * 100).toFixed(1)}%)
                  </text>
                </g>
              ))}
            </svg>
          </div>
        </div>

        <div className="controls-section">
          <div className="confidence-info">
            <p><strong>Confidence Range:</strong> {currentItem.confidence_range}</p>
            <p><strong>Uncertainty Score:</strong> {(currentItem.priority_score * 100).toFixed(1)}%</p>
            <p><strong>Objects Found:</strong> {currentItem.boxes.length}</p>
          </div>

          <div className="actions">
            <button 
              className="btn btn-accept"
              onClick={() => submitFeedback('accept')}
            >
              ✓ Accept All
            </button>
            <button 
              className="btn btn-correct"
              onClick={() => submitFeedback('correct')}
            >
              ✎ Correct
            </button>
            <button 
              className="btn btn-reject"
              onClick={() => submitFeedback('reject')}
            >
              ✗ Reject All
            </button>
          </div>

          {feedback && <p className="feedback-message">{feedback}</p>}

          <div className="navigation">
            <button 
              className="btn btn-secondary"
              onClick={moveToPrevious}
              disabled={currentIndex === 0}
            >
              ← Previous
            </button>
            <button 
              className="btn btn-secondary"
              onClick={moveToNext}
              disabled={currentIndex === items.length - 1}
            >
              Next →
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ImageReview;
