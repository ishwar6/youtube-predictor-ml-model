# features.py
import pandas as pd
import numpy as np
import emoji

def ensure_datetime(df: pd.DataFrame, col='publish_time') -> pd.DataFrame:
    if not pd.api.types.is_datetime64_any_dtype(df[col]):
        df[col] = pd.to_datetime(df[col], errors='coerce')
    return df

def add_temporal_features(df: pd.DataFrame, now_ts=None) -> pd.DataFrame:
    """
    Computes hours_since_publish and views_per_hour.
    now_ts: optional pd.Timestamp (UTC) for reproducible feature calc.
    """
    df = df.copy()
    df = ensure_datetime(df, 'publish_time')

    if now_ts is None:
        now_ts = pd.Timestamp.now(tz='UTC')
    else:
      
        if now_ts.tz is None:
            now_ts = now_ts.tz_localize('UTC')

   
    if df['publish_time'].dt.tz is None:
        df['publish_time'] = df['publish_time'].dt.tz_localize('UTC')

    df['hours_since_publish'] = (now_ts - df['publish_time']).dt.total_seconds() / 3600.0
    df['hours_since_publish'] = df['hours_since_publish'].clip(lower=0.1)

  
    df['views'] = df['views'].fillna(0)
    df['views_per_hour'] = df['views'] / df['hours_since_publish']

    return df

def add_engagement_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Avoid division by zero
    views_safe = df['views'].replace(0, 1)
    df['like_ratio'] = df['likes'].fillna(0) / views_safe
    df['comment_ratio'] = df['comments'].fillna(0) / views_safe

   
    df['like_ratio'] = df['like_ratio'].clip(lower=0.0, upper=1.0)
    df['comment_ratio'] = df['comment_ratio'].clip(lower=0.0, upper=1.0)
    return df

def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['title'] = df['title'].fillna('').astype(str).apply(lambda x: emoji.replace_emoji(x, replace=''))
    df['title_length'] = df['title'].apply(len)
    df['title_num_words'] = df['title'].apply(lambda x: len(x.split()))
    df['title_has_question'] = df['title'].apply(lambda x: 1 if '?' in x else 0)
    df['title_exclamation_count'] = df['title'].apply(lambda x: x.count('!'))
    df['title_num_digits'] = df['title'].apply(lambda x: sum(c.isdigit() for c in x))
    # uppercase ratio (chars)
    def uppercase_ratio(s):
        chars = [c for c in s if c.isalpha()]
        if not chars:
            return 0.0
        up = sum(1 for c in chars if c.isupper())
        return up / len(chars)
    df['title_uppercase_ratio'] = df['title'].apply(uppercase_ratio)

 
    df['description'] = df.get('description', '').fillna('').astype(str).apply(lambda x: emoji.replace_emoji(x, replace=''))
    df['description_length'] = df['description'].apply(len)
    df['description_num_words'] = df['description'].apply(lambda x: len(x.split()))

    return df

def add_channel_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
   
    df['subscriber_count'] = df['subscriber_count'].fillna(0).astype(float)
    subs_safe = df['subscriber_count'].replace(0, 1.0)
    df['views_per_subscriber'] = df['views'].fillna(0) / subs_safe
    df['log_subs'] = np.log1p(df['subscriber_count'])
    return df

def add_timing_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = ensure_datetime(df, 'publish_time')
    df['publish_hour'] = df['publish_time'].dt.hour.fillna(-1).astype(int)
    df['day_of_week'] = df['publish_time'].dt.dayofweek.fillna(-1).astype(int)  
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    return df

def extract_features(df: pd.DataFrame, now_ts=None) -> pd.DataFrame:
    """
    Master feature extraction pipeline.
    """
    df = df.copy()
    df = add_temporal_features(df, now_ts=now_ts)
    df = add_engagement_features(df)
    df = add_text_features(df)
    df = add_channel_features(df)
    df = add_timing_features(df)
    return df
