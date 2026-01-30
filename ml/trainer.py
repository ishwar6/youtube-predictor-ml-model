# pip install imbalanced-learn
import numpy as np
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

# ----- config -----
PROCESSED_DATA_PATH = "data/features.csv"
MODEL_PATH = "data/model.pkl"

FEATURES = [
    'title', 'description',
    'title_length', 'title_num_words', 'title_exclamation_count', 'title_num_digits',
    'title_uppercase_ratio', 'description_length', 'description_num_words',
    'publish_hour', 'day_of_week', 'is_weekend',
    'log_subs',
    'views_per_hour', 'like_ratio', 'comment_ratio', 'views_per_subscriber'
]

NUMERIC_FEATURES = [
    'title_length', 'title_num_words', 'title_exclamation_count', 'title_num_digits',
    'title_uppercase_ratio', 'description_length', 'description_num_words',
    'publish_hour', 'day_of_week', 'is_weekend',
    'log_subs', 'views_per_hour', 'like_ratio', 'comment_ratio', 'views_per_subscriber'
]

TEXT_FEATURES = ['title', 'description']

def load_and_preprocess(input_path):
    df = pd.read_csv(input_path)
    df = df.dropna(subset=['lifecycle_class']).copy()


    # light text cleaning
    df['title'] = df['title'].fillna("").astype(str).str.strip()
    df['description'] = df['description'].fillna("").astype(str).str.strip()

    # transform subscriber_count
    if 'subscriber_count' in df.columns:
        df['log_subs'] = np.log1p(df['subscriber_count'])
    else:
        df['log_subs'] = 0

    X = df.copy()
  
    if 'subscriber_count' in X.columns:
        X['subscriber_count'] = X['log_subs']

    img_emb_cols = [c for c in df.columns if c.startswith('img_emb_')]
    

    
    used_features = FEATURES + img_emb_cols
    X = X[used_features]
    y = df['lifecycle_class']
    
    return X, y, img_emb_cols

def train_model(input_path=PROCESSED_DATA_PATH, model_output=MODEL_PATH):
    X, y, img_cols = load_and_preprocess(input_path)
    print(f"Samples: {len(y)}, Classes: {y.unique().tolist()}")
    print(f"Detected {len(img_cols)} image embedding features.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Dynamic numeric features
    numeric_feats = NUMERIC_FEATURES + img_cols

    # column transformer
    preprocessor = ColumnTransformer(transformers=[
        ('num', SimpleImputer(strategy='constant', fill_value=0), numeric_feats),
        ('title_tfidf', TfidfVectorizer(max_features=800, ngram_range=(1,2), min_df=3, stop_words='english'), 'title'),
        ('desc_tfidf', TfidfVectorizer(max_features=800, ngram_range=(1,2), min_df=3, stop_words='english'), 'description')
    ], remainder='drop')

    # Use imbalanced pipeline optionally
    sampler = RandomOverSampler(random_state=42)
    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1)

    pipeline = ImbPipeline([
        ('pre', preprocessor),
        ('oversample', sampler),       
        ('clf', clf)
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("Performing cross-validation on TRAINING set (f1_macro)...")
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='f1_macro', n_jobs=-1)
    print(f"CV f1_macro: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")


    pipeline.fit(X_train, y_train)


    y_pred = pipeline.predict(X_test)
    print("Test Accuracy:", accuracy_score(y_test, y_pred))
    print("Test F1 macro:", f1_score(y_test, y_pred, average='macro'))
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(pipeline, model_output)
    print("Saved model to", model_output)

if __name__ == '__main__':
    train_model()
