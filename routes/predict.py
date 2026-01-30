from fastapi import APIRouter, HTTPException, File, UploadFile, Form
from typing import Optional
import pandas as pd
import tempfile
import os
from utils.features import extract_features
from utils.image_features import get_single_image_embedding
from ml.inference import predict_video
import datetime
router = APIRouter()

@router.post("/predict")
def predict(
    title: str = Form(...),
    description: str = Form(""),
    subscriber_count: int = Form(10000),
    duration_minutes: Optional[float] = Form(None),
    category: Optional[str] = Form(None),
    publish_time_hour: Optional[int] = Form(None),
    model_type: str = Form("rf"),
    thumbnail: Optional[UploadFile] = File(None)
):
    temp_path = None
    try:

        
        current_time = datetime.datetime.now(datetime.timezone.utc).isoformat()
        
        raw_data = {
            'video_id': ['temp'],
            'title': [title],
            'description': [description],
            'publish_time': [current_time],
            'views': [0],
            'likes': [0],
            'comments': [0],
            'subscriber_count': [subscriber_count]
        }
        
        df_raw = pd.DataFrame(raw_data)
        df_processed = extract_features(df_raw)
        
        if thumbnail:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                temp_path = tmp_file.name
                content = thumbnail.file.read()
                tmp_file.write(content)
            
            img_embeddings = get_single_image_embedding(temp_path)
            
            for key, value in img_embeddings.items():
                df_processed[key] = value
        else:
            for i in range(64):
                df_processed[f'img_emb_{i}'] = 0.0
        
        row_data = df_processed.iloc[0]
        result_row, pred_class, probs = predict_video(row_data=row_data, model_type=model_type)
        
        safe_probs = {}
        try:
            safe_probs = {str(k): float(v) for k, v in probs.items()}
        except Exception as e:
            print(f"Failed to sanitize probs: {e}")

        return {
            "predicted_class": str(pred_class),
            "confidence": float(safe_probs.get(str(pred_class), 0.0)),
            "all_probabilities": safe_probs,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as e:
                print(f"Failed to cleanup temp file: {e}")
