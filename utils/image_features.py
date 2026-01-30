import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import numpy as np
import os
from sklearn.decomposition import PCA
import joblib

# Check for GPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def extract_image_embeddings(df: pd.DataFrame, thumbnails_dir: str, n_components: int = 64) -> pd.DataFrame:
    """
    Extracts ResNet50 embeddings for video thumbnails and dimensionality reduces them.
    Returns: DataFrame with video_id (preserved) + img_emb_0 ... img_emb_{n-1}
    embeddings are normalized.
    """
    
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    model.fc = nn.Identity()
    
    model = model.to(DEVICE)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        weights.transforms().mean,
        weights.transforms().std if hasattr(weights.transforms(), 'std') else transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
  t.
         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Just use standard validation transform
    preprocess = weights.transforms()

    embeddings = []
    valid_indices = []
    video_ids = []

    print(f"Extracting image embeddings for {len(df)} videos on {DEVICE}...")

    # 3. Extract Features
    with torch.no_grad():
        for idx, row in df.iterrows():
            vid = row['video_id']
            img_path = os.path.join(thumbnails_dir, f"{vid}.jpg")
            
            vec = np.zeros(2048, dtype=np.float32)
            
            if os.path.exists(img_path):
                try:
                    img = Image.open(img_path).convert('RGB')
                    img_t = preprocess(img).unsqueeze(0).to(DEVICE)
                    feat = model(img_t)
                    # output of resnet50 with fc=Identity is (1, 2048)
                    vec = feat.cpu().numpy().flatten()
                except Exception as e:
                    print(f"Warning: Failed to process image {img_path}: {e}")
            
            embeddings.append(vec)
            video_ids.append(vid)

    X = np.array(embeddings)
    
  
    n_samples = X.shape[0]

    n_comp_actual = min(n_components, n_samples, X.shape[1])
    
    if n_comp_actual < n_components:
        print(f"Warning: Reduced PCA components from {n_components} to {n_comp_actual} due to sample size.")
    
    if n_comp_actual > 0:
        print(f"Reducing dimensionality from {X.shape[1]} to {n_comp_actual}...")
        pca = PCA(n_components=n_comp_actual, random_state=42)
        X_reduced = pca.fit_transform(X)

        import joblib
        joblib.dump(pca, 'data/pca.pkl')
        print("Saved PCA model to data/pca.pkl")
    else:
        X_reduced = X 

 
    cols = [f"img_emb_{i}" for i in range(X_reduced.shape[1])]
    emb_df = pd.DataFrame(X_reduced, columns=cols)
    emb_df['video_id'] = video_ids
    
    # Reorder to put video_id first
    emb_df = emb_df[['video_id'] + cols]
    
    return emb_df

def get_single_image_embedding(image_path: str, pca_path: str = 'data/pca.pkl') -> dict:
    """
    Extracts embedding for a single image for inference.
    Returns a dictionary of {img_emb_i: value}
    """
    
    # 1. Load PCA
    if not os.path.exists(pca_path):
        # Fallback if no PCA model (e.g. no images during training)
        return {f"img_emb_{i}": 0.0 for i in range(64)}
        
    pca = joblib.load(pca_path)
    
    # 2. Setup Model (CPU is fine for single inference)
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    
    preprocess = weights.transforms()
    
    # 3. Process Image
    try:
        img = Image.open(image_path).convert('RGB')
        img_t = preprocess(img).unsqueeze(0) # Add batch dim
        
        with torch.no_grad():
            feat = model(img_t)
            vec = feat.numpy().flatten().reshape(1, -1)
            
        # 4. Apply PCA
        vec_reduced = pca.transform(vec)[0]
        
        return {f"img_emb_{i}": val for i, val in enumerate(vec_reduced)}
        
    except Exception as e:
        print(f"Error processing single image: {e}")
        # Return zeros on error
        return {f"img_emb_{i}": 0.0 for i in range(pca.n_components_)}
