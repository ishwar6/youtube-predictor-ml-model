import pandas as pd
import os
from utils.features import extract_features
from utils.labels import auto_label
from utils.image_features import extract_image_embeddings

RAW_DATA_PATH = "data/data.csv"
PROCESSED_DATA_PATH = "data/features.csv"

def run_feature_pipeline(input_path: str = RAW_DATA_PATH, output_path: str = PROCESSED_DATA_PATH):
    """
    Loads raw data, transforms it with features, labels it, and saves the result.
    """
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        return

    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)

    # Clean columns immediately
    df.columns = df.columns.str.strip()
    
    # Clean string values (critical for matching video_id with filenames)
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()
    print(f"Initial shape: {df.shape}")
    print(f"Initial columns: {df.columns.tolist()}")

    print("Extracting features...")
    df = extract_features(df)
    
    print("Extracting image features...")
    # Assume thumbnails are in 'data/thumbnails'
    thumbnails_dir = os.path.join("data", "thumbnails")
    if os.path.exists(thumbnails_dir):
        img_df = extract_image_embeddings(df, thumbnails_dir, n_components=64)
        print(f"Merged {img_df.shape[1]-1} image features.")
        # Merge on video_id
        df = pd.merge(df, img_df, on='video_id', how='left')
        # Fill missing embeddings with 0 (for videos without thumbnails in the dir)
        # Identify embedding columns
        emb_cols = [c for c in df.columns if c.startswith('img_emb_')]
        df[emb_cols] = df[emb_cols].fillna(0)
    else:
        print(f"Warning: Thumbnails directory '{thumbnails_dir}' not found. Skipping image features.")

    print("Applying weak labels...")
    df = auto_label(df)
    

    df.columns = df.columns.str.strip()
    print(f"Final columns: {df.columns.tolist()}")
    print(f"Class distribution:\n{df['lifecycle_class'].value_counts()}")

    print(f"Saving processed data to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Done.")

if __name__ == "__main__":
    run_feature_pipeline()
