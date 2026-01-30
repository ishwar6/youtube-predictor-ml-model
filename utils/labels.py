import pandas as pd
import numpy as np

def label_video(row):
    views_per_hour = row['views_per_hour']
    like_ratio = row['like_ratio']

    HIGH_VIEWS_VELOCITY = 15.0
    HIGH_ENGAGEMENT = 0.055
    LOW_VIEWS_VELOCITY = 3.0


    if views_per_hour > HIGH_VIEWS_VELOCITY and like_ratio < HIGH_ENGAGEMENT:
        return "Spike & Die"

    if views_per_hour <= HIGH_VIEWS_VELOCITY and like_ratio >= HIGH_ENGAGEMENT:
        return "Slow Burn"
   
    if views_per_hour <= LOW_VIEWS_VELOCITY and like_ratio < HIGH_ENGAGEMENT:
        return "Flat"

    
    return "Flat"


def auto_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a 'lifecycle_class' column to the DataFrame.
    """

    df['lifecycle_class'] = df.apply(label_video, axis=1)
    
    return df
