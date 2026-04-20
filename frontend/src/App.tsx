import React, { useState } from "react";
import {
  Upload, CheckCircle, AlertCircle, XCircle, 
  SkipForward, Loader, Plus
} from "lucide-react";
import axios from "axios";
import "./App.css";

interface BoundingBox {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  confidence: number;
  class_name: string;
}

interface ReviewItem {
  image_id: string;
  image_path: string;
  image_url: string;
  boxes: BoundingBox[];
  confidence_range: "high" | "medium" | "low";
  average_confidence: number;
}

const App: React.FC = () => {
  const [currentTab, setCurrentTab] = useState<"upload" | "review" | "settings">("upload");
  const [currentCategory, setCurrentCategory] = useState<"high" | "medium" | "low">("high");
  const [reviewItems, setReviewItems] = useState<{ [key: string]: ReviewItem[] }>({ high: [], medium: [], low: [] });
  const [isLoading, setIsLoading] = useState(false);
  const [message, setMessage] = useState<{ type: string; text: string } | null>(null);
  const [stats, setStats] = useState<any>(null);

  const showMessage = (type: string, text: string) => {
    setMessage({ type, text });
    setTimeout(() => setMessage(null), 5000);
  };

  const handleAutoLabel = async () => {
    try {
      setIsLoading(true);
      const response = await axios.post("http://localhost:8000/auto-label");
      const jobId = response.data.job_id;
      
      const reviewResponse = await axios.get("http://localhost:8000/review-items", {
        params: { job_id: jobId, category: "all", limit: 100 }
      });
      
      setReviewItems({
        high: reviewResponse.data.high || [],
        medium: reviewResponse.data.medium || [],
        low: reviewResponse.data.low || []
      });
      setStats(reviewResponse.data.stats);
      setCurrentTab("review");
      showMessage("success", "Auto-labeling complete!");
    } catch (error) {
      showMessage("error", "Auto-labeling failed");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-slate-100">
      <header className="bg-white shadow-sm border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-6 py-6">
          <h1 className="text-3xl font-bold text-slate-900"> Smart Image Labeling</h1>
          <p className="text-slate-600 mt-1">Bounding box review & confirmation system</p>
        </div>
      </header>

      {message && (
        <div className={`mx-6 mt-4 p-4 rounded-lg flex items-center gap-3 fade-in ${
          message.type === "success" ? "bg-green-100 text-green-800" : "bg-red-100 text-red-800"
        }`}>
          {message.type === "success" ? <CheckCircle size={20} /> : <XCircle size={20} />}
          <span className="font-semibold">{message.text}</span>
        </div>
      )}

      <main className="max-w-7xl mx-auto px-6 py-8">
        <div className="flex gap-4 mb-8">
          <button onClick={() => setCurrentTab("upload")} className={`px-6 py-3 font-semibold rounded-lg transition-all ${currentTab === "upload" ? "bg-blue-600 text-white" : "bg-white text-gray-700 hover:bg-gray-50"}`}>
             Upload
          </button>
          <button onClick={() => setCurrentTab("review")} className={`px-6 py-3 font-semibold rounded-lg transition-all ${currentTab === "review" ? "bg-blue-600 text-white" : "bg-white text-gray-700 hover:bg-gray-50"}`}>
             Review
          </button>
        </div>

        {currentTab === "upload" && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            <div className="bg-white rounded-xl p-8 shadow-sm border-2 border-dashed border-blue-300">
              <div className="text-center">
                <Upload className="w-16 h-16 mx-auto mb-4 text-blue-500" />
                <h2 className="text-xl font-bold text-slate-900 mb-2">Sample Images</h2>
                <p className="text-slate-600 mb-6">Upload 100-200 training images</p>
                <button className="px-6 py-3 bg-blue-600 text-white rounded-lg font-semibold hover:bg-blue-700">Select Images</button>
              </div>
            </div>

            <div className="bg-white rounded-xl p-8 shadow-sm border-2 border-dashed border-green-300">
              <div className="text-center">
                <Upload className="w-16 h-16 mx-auto mb-4 text-green-500" />
                <h2 className="text-xl font-bold text-slate-900 mb-2">Batch Images</h2>
                <p className="text-slate-600 mb-6">Upload 3000-5000 images to label</p>
                <button onClick={handleAutoLabel} disabled={isLoading} className={`px-6 py-3 bg-green-600 text-white rounded-lg font-semibold hover:bg-green-700 ${isLoading ? "opacity-50" : ""}`}>
                  {isLoading ? "Processing..." : "Select & Process"}
                </button>
              </div>
            </div>
          </div>
        )}

        {currentTab === "review" && reviewItems[currentCategory]?.length > 0 && (
          <div className="bg-white rounded-xl shadow-sm p-8">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="lg:col-span-2">
                <div className="bg-slate-100 rounded-lg p-6 text-center">
                  <div className="w-full max-w-2xl h-96 bg-slate-200 rounded-lg mx-auto mb-4 flex items-center justify-center text-slate-500">Image Preview</div>
                </div>
              </div>
              <div>
                <h3 className="font-bold text-lg mb-4">Bounding Boxes</h3>
                <div className="space-y-3">
                  <button className="w-full px-4 py-3 bg-green-600 text-white rounded-lg hover:bg-green-700"><CheckCircle size={18} className="inline mr-2" />Confirm</button>
                  <button className="w-full px-4 py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700"><SkipForward size={18} className="inline mr-2" />Skip</button>
                  <button className="w-full px-4 py-3 bg-red-600 text-white rounded-lg hover:bg-red-700"><XCircle size={18} className="inline mr-2" />Reject</button>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
};

export default App;
