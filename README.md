# 🎬 YouTube Post Life-Cycle Predictor

A machine learning tool that predicts how a YouTube video will perform based on its metadata (title, description, thumbnails, timing) **before** you upload it. Designed for small creators (1k-100k subscribers) to optimize their content strategy.

## 🌟 Features

- **Pre-Upload Predictions**: Analyze video performance before publishing
- **Lifecycle Classification**: Predicts video behavior patterns:
  - **Slow Burn** 🔥 - Steady, long-term growth (evergreen content)
  - **Spike & Die** 📈📉 - Quick viral spike then rapid decline
  - **Flat** 📊 - Minimal engagement and views
- **AI-Powered Explanations**: Get insights from GPT-4o-mini on why your video got its prediction
- **Modern Web UI**: Clean, responsive React interface
- **Fast API**: Sub-second predictions with FastAPI backend

## 📊 Model Performance

Our Random Forest model achieves excellent results:

```
Test Accuracy: 95.2%
Test F1 Score (Macro): 94.3%

Classification Report:
              precision    recall  f1-score   support
        Flat       0.97      0.96      0.96       517
   Slow Burn       0.92      0.94      0.93       171
 Spike & Die       0.91      0.96      0.93       119
```

---

## � Quick Start

### Prerequisites

- **Python 3.11+**
- **Node.js 18+**
- **uv** (Python package manager) - [Install here](https://github.com/astral-sh/uv)
- **OpenAI API Key** (optional, for explanations)

### 1. Clone the Repository

```bash
git clone 
cd yt_lifecycle_predictor
```

### 2. Backend Setup (Python + uv)

```bash
# Install Python dependencies with uv
uv sync

# Activate virtual environment
# Windows:
.venv\Scripts\activate

# macOS/Linux:
source .venv/bin/activate

# Create .env file with your OpenAI API key (optional)
echo "OPENAI_API_KEY=your_key_here" > .env
```

### 3. Frontend Setup (React)

```bash
cd frontend
npm install
cd ..
```

### 4. Start the Application

**Terminal 1 - Backend API:**
```bash
uvicorn main:app --reload --port 8000
```

**Terminal 2 - Frontend:**
```bash
cd frontend
npm run dev
```

**Open your browser:**
Visit [http://localhost:5173](http://localhost:5173)

---

## 🛠️ CLI Tools

The project includes powerful command-line tools for data processing and model training:

### Feature Engineering
```bash
python main.py features --input data/data.csv --output data/features.csv
```

### Train Model
```bash
python main.py train --input data/features.csv --model data/model.pkl
```

### Explain Prediction
```bash
# Random video
python main.py explain

# Specific video ID
python main.py explain --video_id ABC123

# Specific row
python main.py explain --row 42
```

---

## 📁 Project Structure

```
yt_lifecycle_predictor/
├── data/                      # Data files
│   ├── data.csv              # Raw video data
│   ├── features.csv          # Processed features
│   ├── model.pkl             # Trained model
│   └── pca.pkl               # PCA for image embeddings
├── routes/                    # API endpoints
│   ├── predict.py            # /predict endpoint
│   └── explain.py            # /explain endpoint
├── ml/                        # ML modules
│   ├── inference.py          # Prediction logic
│   ├── trainer.py            # Model training
│   └── explain.py            # LLM explanations
├── utils/                     # Utilities
│   ├── features.py           # Feature extraction
│   ├── image_features.py     # Thumbnail embeddings
│   ├── labels.py             # Auto-labeling
│   └── pipeline.py           # Data pipeline
├── frontend/                  # React frontend
│   ├── src/
│   │   ├── App.jsx           # Main component
│   │   └── App.css           # Styles
│   └── package.json
├── main.py                    # FastAPI app + CLI tools
├── .env                       # Environment variables
├── pyproject.toml            # Python dependencies (uv)
└── README.md
```

---



## 🔑 Environment Variables

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=sk-your-openai-key-here
YOUTUBE_API_KEY=your-youtube-api-key  # Optional
```

**Note**: The OpenAI API key is only needed for the explanation feature.

---

## 🐛 Troubleshooting



### Model Not Found Error
```bash
# Train the model first
python main.py train
```

### Virtual Environment Issues
```bash
# Recreate venv
rm -rf .venv
uv sync
.venv\Scripts\activate  # Windows
```

### Frontend Build Issues
```bash
cd frontend
rm -rf node_modules package-lock.json
npm install
```

---

## 📝 API Endpoints

### `GET /`
Health check endpoint.

**Response:**
```json
{
  "message": "YouTube Lifecycle Predictor API is running."
}
```

### `POST /predict`
Predict video lifecycle.

**Form Data:**
- `title` (required): Video title
- `description` (optional): Video description
- `subscriber_count` (optional): Channel subscribers (default: 10000)
- `category` (optional): Video category
- `thumbnail` (optional): Video thumbnail file

**Response:**
```json
{
  "predicted_class": "Slow Burn",
  "confidence": 0.87,
  "all_probabilities": {
    "Slow Burn": 0.87,
    "Spike & Die": 0.08,
    "Flat": 0.05
  }
}
```

### `POST /explain`
Get AI explanation for prediction.

**JSON Body:**
```json
{
  "title": "10 Python Tips",
  "views": 0,
  "views_per_hour": 0,
  "like_ratio": 0,
  "predicted_class": "Slow Burn"
}
```

**Response:**
```json
{
  "explanation": "Your video is predicted as 'Slow Burn' because..."
}
```

---
