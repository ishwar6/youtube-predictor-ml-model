from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import argparse

# Load environment variables
load_dotenv()

# FastAPI app
app = FastAPI(title="YouTube Lifecycle Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from routes.predict import router as predict_router
from routes.explain import router as explain_router

app.include_router(predict_router)
app.include_router(explain_router)

@app.get("/")
def read_root():
    return {"message": "YouTube Lifecycle Predictor API is running."}

# CLI functionality
def cli_main():
    from utils.pipeline import run_feature_pipeline
    
    parser = argparse.ArgumentParser(description="YouTube Life-Cycle Predictor Tool")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: features
    input_parser = subparsers.add_parser("features", help="Run feature engineering pipeline")
    input_parser.add_argument("--input", type=str, default="data/data.csv", help="Path to input raw CSV")
    input_parser.add_argument("--output", type=str, default="data/features.csv", help="Path to output processed CSV")

    # Command: train
    train_parser = subparsers.add_parser("train", help="Train the life-cycle classification model")
    train_parser.add_argument("--input", type=str, default="data/features.csv", help="Path to input features CSV")
    train_parser.add_argument("--model", type=str, default="data/model.pkl", help="Path to output model file")

    # Command: explain
    explain_parser = subparsers.add_parser("explain", help="Explain a video prediction")
    explain_parser.add_argument("--video_id", type=str, help="Video ID to explain (optional, random if omitted)")
    explain_parser.add_argument("--row", type=int, help="Row index (optional)")

    args = parser.parse_args()

    if args.command == "features":
        run_feature_pipeline(args.input, args.output)
    elif args.command == "train":
        from ml.trainer import train_model
        train_model(args.input, args.model)
    elif args.command == "explain":
        from ml.inference import predict_video
        from ml.explain import get_llm_explanation
        
        try:
            row, pred_class, probs = predict_video(video_id=args.video_id, row_index=args.row)
            
            print(f"\nVideo: {row['title']}")
            print(f"ID: {row['video_id']}")
            print(f"Predicted Class: {pred_class} (Confidence: {probs[pred_class]:.2f})")
            print("-" * 30)
            
            explanation = get_llm_explanation(row.to_dict(), pred_class)
            print("Explanation:")
            print(explanation)
            
        except Exception as e:
            print(f"Error: {e}")
            
    else:
        parser.print_help()

if __name__ == "__main__":
    cli_main()
