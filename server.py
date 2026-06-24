from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import pandas as pd
import numpy as np
import joblib
import uvicorn
from collections import Counter
import warnings
import tensorflow as tf
import os

warnings.filterwarnings('ignore')

app = FastAPI()

# Allow CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained models and scalers
try:
    rf_model = joblib.load("random_forest_model.pkl") if os.path.exists("random_forest_model.pkl") else None
    xgb_model = joblib.load("xgboost_model.pkl") if os.path.exists("xgboost_model.pkl") else None
    lgb_model = joblib.load("lightgbm_model.pkl") if os.path.exists("lightgbm_model.pkl") else None
    
    lr_model = joblib.load("logistic_regression_model.pkl") if os.path.exists("logistic_regression_model.pkl") else None
    lr_scaler = joblib.load("logistic_regression_scaler.pkl") if os.path.exists("logistic_regression_scaler.pkl") else None
    
    mlp_model = tf.keras.models.load_model("mlp_model.keras") if os.path.exists("mlp_model.keras") else None
    mlp_scaler = joblib.load("mlp_scaler.pkl") if os.path.exists("mlp_scaler.pkl") else None
    
    gru_model = tf.keras.models.load_model("gru_model.keras") if os.path.exists("gru_model.keras") else None
    gru_scaler = joblib.load("gru_scaler.pkl") if os.path.exists("gru_scaler.pkl") else None
    
    le = joblib.load("label_encoder.pkl")
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")

class Event(BaseModel):
    wordId: str
    word: str
    duration: float
    direction: str
    percentage: float
    endTime: float

class PredictRequest(BaseModel):
    events: List[Event]
    modelType: str = "randomforest"

def parse_wordid_parts(wid):
    try:
        parts = str(wid).split('-')
        return int(parts[0]), int(parts[1])
    except:
        return 0, 0

@app.post("/predict")
def predict_cognitive_state(request: PredictRequest):
    events = request.events
    modelType = request.modelType.lower()

    if not events:
        return {"predictedState": "focused"} # Default fallback

    # Convert events to DataFrame
    df = pd.DataFrame([e.dict() for e in events])
    
    # Map standard fields
    df['Duration'] = df['duration']
    df['Direction'] = df['direction']
    df['Word'] = df['word']
    df['WordID'] = df['wordId']
    df['Percentage'] = df['percentage']

    # Base transformations for all models
    df['log_duration'] = np.log1p(df['Duration'])
    df['word_len'] = df['Word'].astype(str).str.len()
    df['is_backward'] = (df['Direction'] == 'backward').astype(int)
    
    word_ids = df['WordID'].apply(parse_wordid_parts)
    df['sentence_idx'] = [x[0] for x in word_ids]
    df['word_pos'] = [x[1] for x in word_ids]
    
    # wordid for advanced models
    df['wordid'] = [x[0] * 1000 + x[1] for x in word_ids]
    df['wordid_encoded'] = df['wordid']
    
    std_dev = df['Duration'].std()
    if pd.isna(std_dev) or std_dev == 0:
        std_dev = 1e-9
    df['duration_z'] = (df['Duration'] - df['Duration'].mean()) / std_dev
    
    df['rolling_mean_dur'] = df['Duration'].rolling(3, min_periods=1).mean()
    
    # Advanced features for LightGBM, MLP, LR
    df['reading_speed'] = df['word_len'] / (df['Duration'] + 1e-9)
    df['reading_speed_z'] = (df['reading_speed'] - df['reading_speed'].mean()) / (df['reading_speed'].std() + 1e-9)
    df['prev_duration'] = df['Duration'].shift(1).fillna(df['Duration'].mean())
    df['prev_word_len'] = df['word_len'].shift(1).fillna(df['word_len'].mean())
    df['prev_is_backward'] = df['is_backward'].shift(1).fillna(0)
    df['duration_change'] = df['Duration'].diff().fillna(0)
    df['duration_change_abs'] = np.abs(df['duration_change'])
    df['word_len_change'] = df['word_len'].diff().fillna(0)
    df['word_len_change_abs'] = np.abs(df['word_len_change'])
    df['duration_ratio'] = df['Duration'] / (df['rolling_mean_dur'] + 1e-9)
    df['word_len_ratio'] = df['word_len'] / (df['word_len'].rolling(5, min_periods=1).mean() + 1e-9)
    df['rolling_5_mean'] = df['Duration'].rolling(5, min_periods=1).mean()
    df['rolling_5_std'] = df['Duration'].rolling(5, min_periods=1).std().fillna(0)
    df['rolling_10_mean'] = df['Duration'].rolling(10, min_periods=1).mean()
    df['rolling_10_std'] = df['Duration'].rolling(10, min_periods=1).std().fillna(0)
    df['session_position'] = range(len(df))
    df['session_position_pct'] = df['session_position'] / len(df)
    df['duration_x_word_len'] = df['Duration'] * df['word_len']
    df['duration_x_backward'] = df['Duration'] * df['is_backward']
    df['word_len_x_backward'] = df['word_len'] * df['is_backward']
    
    duration_mean = df['Duration'].mean()
    duration_std = df['Duration'].std()
    df['duration_outlier'] = ((df['Duration'] > duration_mean + 2 * duration_std) | 
                              (df['Duration'] < duration_mean - 2 * duration_std)).astype(int)
    df['cumulative_duration'] = df['Duration'].cumsum()
    df['cumulative_backward'] = df['is_backward'].cumsum()
    
    # Filter to only the last 10 seconds
    max_time = df['endTime'].max()
    recent_indices = df[df['endTime'] >= max_time - 10000].index
    
    if len(recent_indices) == 0:
        return {"predictedState": "focused"}
        
    df_recent = df.iloc[recent_indices].copy()
    df_recent['percentage'] = df_recent['Percentage']
    df_recent['duration'] = df_recent['Duration']
    
    preds = None
    
    # Route to appropriate model logic
    if modelType in ["randomforest", "xgboost"]:
        FEATURES = ['Duration', 'log_duration', 'duration_z', 'rolling_mean_dur', 'word_len', 'word_pos', 'is_backward', 'Percentage']
        X_recent = df_recent[FEATURES].fillna(0).values
        if modelType == "xgboost" and xgb_model:
            preds = xgb_model.predict(X_recent)
        elif rf_model:
            preds = rf_model.predict(X_recent)
            
    elif modelType in ["lightgbm", "logisticregression", "mlp"]:
        # 31 features
        FEATURES = [
            "duration", "log_duration", "duration_z", "rolling_mean_dur",
            "word_len", "is_backward", "percentage", "wordid",
            "reading_speed", "reading_speed_z",
            "prev_duration", "prev_word_len", "prev_is_backward",
            "duration_change", "duration_change_abs", "word_len_change", "word_len_change_abs",
            "duration_ratio", "word_len_ratio",
            "rolling_5_mean", "rolling_5_std", "rolling_10_mean", "rolling_10_std",
            "session_position", "session_position_pct",
            "duration_x_word_len", "duration_x_backward", "word_len_x_backward",
            "duration_outlier",
            "cumulative_duration", "cumulative_backward"
        ]
        X_recent = df_recent[FEATURES].fillna(0).values
        
        if modelType == "lightgbm" and lgb_model:
            preds_prob = lgb_model.predict(X_recent)
            preds = np.argmax(preds_prob, axis=1)
        elif modelType == "logisticregression" and lr_model and lr_scaler:
            X_scaled = lr_scaler.transform(X_recent)
            preds = lr_model.predict(X_scaled)
        elif modelType == "mlp" and mlp_model and mlp_scaler:
            X_scaled = mlp_scaler.transform(X_recent)
            preds_prob = mlp_model.predict(X_scaled, verbose=0)
            preds = np.argmax(preds_prob, axis=1)

    elif modelType == "gru" and gru_model and gru_scaler:
        # scale
        df_scaled = df_recent.copy()
        cols_to_scale = ['Duration', 'log_duration', 'duration_z', 'rolling_mean_dur', 'word_len', 'Percentage', 'wordid_encoded']
        scaled_vals = gru_scaler.transform(df_scaled[cols_to_scale].fillna(0))
        for i, c in enumerate(cols_to_scale):
            df_scaled[c + "_scaled"] = scaled_vals[:, i]
        
        # Prepare sequence X: (1, seq_length, 8)
        seq_len = len(df_scaled)
        max_length = gru_model.input_shape[1]
        if max_length is None:
            max_length = 151
        
        X_seq = np.zeros((1, max_length, 8))
        for t, (_, row) in enumerate(df_scaled.iterrows()):
            if t >= max_length:
                break
            X_seq[0, t, 0] = row["Duration_scaled"]
            X_seq[0, t, 1] = row["log_duration_scaled"]
            X_seq[0, t, 2] = row["duration_z_scaled"]
            X_seq[0, t, 3] = row["rolling_mean_dur_scaled"]
            X_seq[0, t, 4] = row["word_len_scaled"]
            X_seq[0, t, 5] = row["is_backward"]
            X_seq[0, t, 6] = row["Percentage_scaled"]
            X_seq[0, t, 7] = row["wordid_encoded_scaled"]
            
        preds_prob = gru_model.predict(X_seq, verbose=0)
        preds = np.argmax(preds_prob, axis=1)

    # Fallback if preds is still None
    if preds is None:
        if rf_model:
            FEATURES_FB = ['Duration', 'log_duration', 'duration_z', 'rolling_mean_dur', 'word_len', 'word_pos', 'is_backward', 'Percentage']
            preds = rf_model.predict(df_recent[FEATURES_FB].fillna(0).values)
        else:
            return {"predictedState": "focused"}

    pred_labels = le.inverse_transform(preds)
    
    print(f"\n--- Sequence Predictions for {modelType} ---")
    print(f"Predicted states sequence: {pred_labels.tolist()}")
    
    # Aggregate prediction: prioritize non-focused states
    non_focused_labels = [label for label in pred_labels if label != "focused"]
    
    if non_focused_labels:
        final_prediction = Counter(non_focused_labels).most_common(1)[0][0]
    else:
        final_prediction = "focused"
        
    return {"predictedState": final_prediction}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
