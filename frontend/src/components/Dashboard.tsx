// Dashboard.tsx - System statistics and metrics
import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './Dashboard.css';

interface SystemStats {
  total_images: number;
  auto_accepted: number;
  auto_rejected: number;
  pending_review: number;
  model_version: string;
  effort_reduction_pct: number;
}

export const Dashboard: React.FC = () => {
  const [stats, setStats] = useState<SystemStats | null>(null);
  const [loading, setLoading] = useState(true);
  const apiBaseUrl = process.env.REACT_APP_API_URL || 'http://localhost:8000';

  useEffect(() => {
    loadStatistics();
    const interval = setInterval(loadStatistics, 5000); // Refresh every 5 seconds
    return () => clearInterval(interval);
  }, []);

  const loadStatistics = async () => {
    try {
      const response = await axios.get(`${apiBaseUrl}/statistics`);
      setStats(response.data);
    } catch (error) {
      console.error('Failed to load statistics:', error);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return <div className="dashboard-container"><p>Loading statistics...</p></div>;
  }

  if (!stats) {
    return <div className="dashboard-container"><p>Unable to load statistics</p></div>;
  }

  const totalProcessed = stats.auto_accepted + stats.auto_rejected + stats.pending_review;
  const acceptanceRate = totalProcessed > 0 ? ((stats.auto_accepted / totalProcessed) * 100).toFixed(1) : 0;

  return (
    <div className="dashboard-container">
      <h2>System Dashboard</h2>
      
      <div className="stats-grid">
        <div className="stat-card total">
          <div className="stat-number">{stats.total_images}</div>
          <div className="stat-label">Total Images</div>
        </div>

        <div className="stat-card accepted">
          <div className="stat-number">{stats.auto_accepted}</div>
          <div className="stat-label">Auto-Accepted</div>
          <div className="stat-subtext">{acceptanceRate}% of processed</div>
        </div>

        <div className="stat-card rejected">
          <div className="stat-number">{stats.auto_rejected}</div>
          <div className="stat-label">Auto-Rejected</div>
        </div>

        <div className="stat-card pending">
          <div className="stat-number">{stats.pending_review}</div>
          <div className="stat-label">Pending Review</div>
        </div>
      </div>

      <div className="metrics-section">
        <div className="metric-box">
          <h3>📊 Effort Reduction</h3>
          <div className="metric-display">
            <span className="metric-value">{stats.effort_reduction_pct.toFixed(1)}%</span>
            <p className="metric-description">of manual work saved</p>
          </div>
        </div>

        <div className="metric-box">
          <h3>🤖 Model Version</h3>
          <div className="metric-display">
            <span className="metric-value">{stats.model_version}</span>
            <p className="metric-description">current model in use</p>
          </div>
        </div>

        <div className="metric-box">
          <h3>⚙️ System Status</h3>
          <div className="metric-display">
            <span className="metric-value" style={{ color: '#4CAF50' }}>✓ Online</span>
            <p className="metric-description">all systems operational</p>
          </div>
        </div>
      </div>

      <div className="info-section">
        <h3>System Information</h3>
        <p>
          This system uses AI-powered auto-labeling with human-in-the-loop review to dramatically reduce 
          annotation effort. The confidence filtering automatically accepts high-confidence predictions 
          and rejects low-confidence ones, while uncertain predictions are sent for human review.
        </p>
        <p>
          The more you label and correct, the better the model becomes, further reducing future effort.
        </p>
      </div>

      <button className="btn-refresh" onClick={loadStatistics}>
        🔄 Refresh Statistics
      </button>
    </div>
  );
};

export default Dashboard;
