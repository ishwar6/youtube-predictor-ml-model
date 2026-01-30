import { useState } from 'react'
import './App.css'

const LifecycleVisual = ({ type }) => {
  const classMapping = {
    'Flat': { color: '#3b82f6', label: 'Flat' },
    'Slow Burn': { color: '#f59e0b', label: 'Slow Burn' },
    'Spike & Die': { color: '#10b981', label: 'Spike & Die' }
  };

  const config = classMapping[type] || { color: '#6b7280', label: type };
  
  let path = "";
  if (type === 'Spike & Die') {
    path = "M10,70 Q30,20 40,25 Q50,30 60,50 Q70,70 90,85";
  } else if (type === 'Flat') {
    path = "M10,60 Q30,58 50,62 Q70,60 90,61";
  } else if (type === 'Slow Burn') {
    path = "M10,80 Q30,70 50,55 Q70,35 90,20";
  } else {
    path = "M10,60 Q50,50 90,40";
  }
  
  return (
    <svg viewBox="0 0 100 100" className="lifecycle-chart">
      <defs>
        <linearGradient id={`gradient-${type}`} x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor={config.color} stopOpacity="0.8" />
          <stop offset="100%" stopColor={config.color} stopOpacity="1" />
        </linearGradient>
      </defs>
      <path 
        d={path} 
        fill="none" 
        stroke={`url(#gradient-${type})`} 
        strokeWidth="3.5" 
        strokeLinecap="round"
        style={{ filter: `drop-shadow(0 0 8px ${config.color})` }}
      />
      <text x="50" y="97" textAnchor="middle" fontSize="10" fill="#71717a" fontWeight="600">TIME</text>
      <text x="5" y="50" textAnchor="middle" fontSize="10" fill="#71717a" fontWeight="600" transform="rotate(-90 5,50)">VIEWS</text>
    </svg>
  )
}

function App() {
  const [formData, setFormData] = useState({
    title: '',
    description: '',
    subscriber_count: '',
    duration_minutes: '',
    category: 'Gaming',
    publish_time: '',
    thumbnail: null
  })

  const [result, setResult] = useState(null)
  const [explanation, setExplanation] = useState('')
  const [loading, setLoading] = useState(false)
  const [explaining, setExplaining] = useState(false)

  const [modalOpen, setModalOpen] = useState(false)
  const [modelType, setModelType] = useState('rf')

  const handleChange = (e) => {
    const { name, value, files } = e.target
    if (name === 'thumbnail') {
        setFormData(prev => ({ ...prev, thumbnail: files[0] }))
    } else {
        setFormData(prev => ({ ...prev, [name]: value }))
    }
  }

  const handlePredict = async (e) => {
    e.preventDefault()
    setLoading(true)
    setModalOpen(false)

    try {
      const data = new FormData()
      data.append('title', formData.title)
      data.append('description', formData.description)
      data.append('subscriber_count', formData.subscriber_count)
      
      if (formData.duration_minutes) data.append('duration_minutes', formData.duration_minutes)
      if (formData.category) data.append('category', formData.category)
      
      if (formData.publish_time) {
          const dt = new Date(formData.publish_time)
          data.append('publish_time_hour', dt.getHours())
      }

      if (formData.thumbnail) {
          data.append('thumbnail', formData.thumbnail)
      }
      
      data.append('model_type', modelType)

      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        body: data
      })
      
      if (!response.ok) throw new Error('Prediction failed')
      
      const resultData = await response.json()
      setResult(resultData)
      
      fetchExplanation(resultData, formData)
      
    } catch (error) {
      console.error(error)
      alert('Error predicting video lifecycle.')
      setLoading(false)
    }
  }

  const fetchExplanation = async (predictionData, inputData) => {
    setExplaining(true)
    try {
      const explainPayload = {
        title: inputData.title,
        views: 0, 
        views_per_hour: 0,
        like_ratio: 0,
        predicted_class: predictionData.predicted_class
      }

      const response = await fetch('http://localhost:8000/explain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(explainPayload)
      })

      if (response.ok) {
        const data = await response.json()
        setExplanation(data.explanation)
      }
    } catch (error) {
      console.error("Explanation error:", error)
    } finally {
      setExplaining(false)
      setLoading(false)
    }
  }

  const resetApp = () => {
    setResult(null)
    setExplanation('')
    setFormData({
      title: '',
      description: '',
      subscriber_count: '',
      duration_minutes: '',
      category: 'Gaming',
      publish_time: '',
      thumbnail: null
    })
  }

  return (
    <div className="app">
      {!result && !loading && (
        <div className="hero-section">
          <div className="hero-content">
            <div className="logo-badge">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M13 2L3 14h8l-1 8 10-12h-8l1-8z" fill="url(#gradient-logo)" />
                <defs>
                  <linearGradient id="gradient-logo" x1="3" y1="2" x2="21" y2="22" gradientUnits="userSpaceOnUse">
                    <stop stopColor="#3b82f6" />
                    <stop offset="1" stopColor="#8b5cf6" />
                  </linearGradient>
                </defs>
              </svg>
              <span>PREDICTOR STUDIO</span>
            </div>
            
            <h1 className="hero-title">
              Predict Your Video's
              <span className="gradient-text"> Lifecycle</span>
            </h1>
            
            <p className="hero-subtitle">
              Test your video packaging before upload. Get AI-powered insights on how your content will perform.
            </p>
            
            <button className="hero-cta" onClick={() => setModalOpen(true)}>
              <span className="cta-icon">✨</span>
              Start Prediction
              <span className="cta-arrow">→</span>
            </button>
            
            <div className="feature-grid">
              <div className="feature-card">
                <div className="feature-icon">📊</div>
                <h3>Lifecycle Analysis</h3>
                <p>Understand your video's growth pattern</p>
              </div>
              <div className="feature-card">
                <div className="feature-icon">🎯</div>
                <h3>AI Insights</h3>
                <p>Get detailed explanations of predictions</p>
              </div>
              <div className="feature-card">
                <div className="feature-icon">⚡</div>
                <h3>Instant Results</h3>
                <p>Real-time predictions in seconds</p>
              </div>
            </div>
          </div>
        </div>
      )}

      {loading && (
        <div className="loading-screen">
          <div className="loading-content">
            <div className="spinner"></div>
            <h2>Analyzing Your Video...</h2>
            <p>Processing metadata and generating predictions</p>
          </div>
        </div>
      )}

      {result && !loading && (
        <div className="results-view fade-in">
          <div className="results-header">
            <div>
              <h1 className="results-title">Prediction Results</h1>
              <p className="results-subtitle">Based on your video metadata</p>
            </div>
            <button className="reset-button" onClick={resetApp}>
              <span>← New Prediction</span>
            </button>
          </div>

          <div className="results-grid">
            <div className={`result-card ${result.predicted_class.toLowerCase().replace(/ /g, '-')}`}>
              <div className="result-header">
                <h2>{result.predicted_class}</h2>
                <span className="confidence-badge">{(result.confidence * 100).toFixed(0)}% Confident</span>
              </div>
              
              <div className="visual-wrapper">
                <LifecycleVisual type={result.predicted_class} />
              </div>

              <div className="explanation-box">
                {explaining ? (
                  <div className="skeleton-loader">
                    <div className="line"></div>
                    <div className="line"></div>
                    <div className="line"></div>
                  </div>
                ) : (
                   <p>{explanation || "No explanation available."}</p>
                )}
              </div>
            </div>

            <div className="metadata-card">
              <h3>Your Video Details</h3>
              <div className="metadata-item">
                <span className="metadata-label">Title</span>
                <span className="metadata-value">{formData.title}</span>
              </div>
              <div className="metadata-item">
                <span className="metadata-label">Subscribers</span>
                <span className="metadata-value">{Number(formData.subscriber_count).toLocaleString()}</span>
              </div>
              <div className="metadata-item">
                <span className="metadata-label">Category</span>
                <span className="metadata-value">{formData.category}</span>
              </div>
              {formData.duration_minutes && (
                <div className="metadata-item">
                  <span className="metadata-label">Duration</span>
                  <span className="metadata-value">{formData.duration_minutes} mins</span>
                </div>
              )}
              {formData.thumbnail && (
                <div className="metadata-item">
                  <span className="metadata-label">Thumbnail</span>
                  <span className="metadata-value">✓ Uploaded</span>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {modalOpen && (
        <div className="modal-overlay" onClick={() => setModalOpen(false)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h2>Enter Video Details</h2>
              <button className="modal-close" onClick={() => setModalOpen(false)}>×</button>
            </div>
            
            <form onSubmit={handlePredict}>
              
              <div className="form-group model-selector-group">
                <label>Select Prediction Model</label>
                <div className="model-options">
                  <div 
                    className={`model-card ${modelType === 'rf' ? 'selected' : ''}`}
                    onClick={() => setModelType('rf')}
                  >
                    <div className="model-header">
                      <span className="model-radio"></span>
                      <strong>Random Forest</strong>
                    </div>
                    <p className="model-desc">Best for general patterns, robust to noise, and simpler interpretations.</p>
                  </div>
                  
                  <div 
                    className={`model-card ${modelType === 'xgb' ? 'selected' : ''}`}
                    onClick={() => setModelType('xgb')}
                  >
                    <div className="model-header">
                      <span className="model-radio"></span>
                      <strong>XGBoost</strong>
                    </div>
                    <p className="model-desc">Gradient boosting for high performance, often higher accuracy on complex data.</p>
                  </div>
                </div>
              </div>
              <div className="form-group">
                <label>Video Title *</label>
                <input 
                  name="title" 
                  value={formData.title} 
                  onChange={handleChange} 
                  placeholder="e.g., My First Vlog in Tokyo"
                  required 
                />
              </div>
              
              <div className="form-group">
                <label>Description *</label>
                <textarea 
                  name="description" 
                  value={formData.description} 
                  onChange={handleChange} 
                  placeholder="Brief description of your content..."
                  rows="3"
                  required
                />
              </div>

              <div className="form-group">
                <label>Subscriber Count *</label>
                <input 
                  type="number"
                  name="subscriber_count" 
                  value={formData.subscriber_count} 
                  onChange={handleChange} 
                  placeholder="e.g., 1000"
                  required 
                />
              </div>

              <div className="form-row">
                  <div className="form-group">
                      <label>Duration (mins)</label>
                      <input 
                          type="number"
                          step="0.1"
                          name="duration_minutes" 
                          value={formData.duration_minutes} 
                          onChange={handleChange} 
                          placeholder="10.5"
                      />
                  </div>
                  <div className="form-group">
                      <label>Category</label>
                      <input 
                          type="text"
                          name="category" 
                          value={formData.category} 
                          onChange={handleChange}
                          placeholder="e.g., Gaming, Vlog, Tech"
                      />
                  </div>
              </div>

              <div className="form-group">
                 <label>Thumbnail Image</label>
                 <input 
                   type="file" 
                   name="thumbnail" 
                   onChange={handleChange} 
                   accept="image/*"
                 />
              </div>

              <div className="form-group">
                 <label>Planned Publish Time</label>
                 <input 
                   type="datetime-local" 
                   name="publish_time" 
                   value={formData.publish_time} 
                   onChange={handleChange} 
                 />
              </div>

              <div className="modal-actions">
                <button type="button" className="secondary-button" onClick={() => setModalOpen(false)}>
                  Cancel
                </button>
                <button type="submit" className="primary-button">
                  Predict Lifecycle
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
