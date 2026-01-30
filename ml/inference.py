import pandas as pd
import numpy as np
import joblib
import os
from ml.trainer import FEATURES

MODEL_PATH = "data/model.pkl"
DATA_PATH = "data/features.csv"

def predict_video(video_id: str = None, row_index: int = None, row_data: pd.Series = None, model_path: str = MODEL_PATH, data_path: str = DATA_PATH):
    """
    Predicts lifecycle class for a video and returns the row + class.
    Can accept a specific video_id/row_index (from CSV) OR a direct row_data Series.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run 'train' first.")
    
    
  
    clf_obj = joblib.load(model_path)
    if isinstance(clf_obj, dict) and "pipeline" in clf_obj:
        model = clf_obj["pipeline"]
        encoder = clf_obj.get("encoder")
    else:
        model = clf_obj
        encoder = None

    if row_data is not None:
        row = row_data
    else:
        df = pd.read_csv(data_path)
        
    
        if video_id:
      
            df['video_id'] = df['video_id'].astype(str).str.strip()
            row = df[df['video_id'] == video_id.strip()]
            if row.empty:
                raise ValueError(f"Video ID {video_id} not found based on {data_path}")
            row = row.iloc[0]
        elif row_index is not None:
            if row_index >= len(df):
                raise IndexError("Row index out of bounds")
            row = df.iloc[row_index]
        else:
            # Pick a random one
            row = df.sample(1).iloc[0]
    
   
    if 'title' in row.index:
        row['title'] = str(row['title']) if pd.notna(row['title']) else ""
    if 'description' in row.index:
        row['description'] = str(row['description']) if pd.notna(row['description']) else ""
        
   
    input_data = row.copy()
    if 'subscriber_count' in input_data.index:
        # Avoid log(0)
        val = input_data['subscriber_count']
        if val < 0: val = 0
        input_data['subscriber_count'] = np.log1p(val)
 
    features_list = FEATURES
    if isinstance(clf_obj, dict) and "features" in clf_obj:
        features_list = clf_obj["features"] # Should ideally use this if available
    
    
    img_cols = [c for c in input_data.index if c.startswith('img_emb_')]

    expected_img_cols = [f"img_emb_{i}" for i in range(64)]
    
    final_features = list(features_list)
    for col in expected_img_cols:
        if col in input_data.index:
            final_features.append(col)
        else:
            # If model expects it but it's missing, we must fill 0 (api.py should have done this, but duplicate for safety)
            input_data[col] = 0.0
            final_features.append(col)

    X_input = pd.DataFrame([input_data[final_features]])
    
    # Predict
    prediction_raw = model.predict(X_input)[0]
    probabilities = model.predict_proba(X_input)[0]
    
    # Decode label if needed
    if encoder:
        prediction = encoder.inverse_transform([prediction_raw])[0]
        class_probs = {k: float(v) for k, v in zip(encoder.classes_, probabilities)}
    else:
        prediction = prediction_raw
        class_probs = {str(k): float(v) for k, v in zip(model.classes_, probabilities)}
    
    # Convert prediction to native string if numpy
    if hasattr(prediction, 'item'):
        prediction = prediction.item()
    
    return row, str(prediction), class_probs
