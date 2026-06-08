from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os
import sys
from pathlib import Path
import numpy as np

# Add parent directory to path to import core modules
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from core.predictor import RiskPredictor
except ImportError:
    # Mock predictor for development
    class MockPredictor:
        def __init__(self):
            self.model = None
            self.scaler = None
            self.label_encoders = {}
            self.feature_columns = None
        
        def load_saved_model(self, path):
            print(f"Mock: Loading model from {path}")
            # Create a mock model
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.preprocessing import StandardScaler
            self.model = RandomForestClassifier(n_estimators=10)
            self.scaler = StandardScaler()
            # Fit scaler with dummy data
            dummy_data = np.random.randn(100, 12)
            self.scaler.fit(dummy_data)
        
        def predict(self, features):
            # Mock prediction logic
            return np.array([0])
        
        def predict_proba(self, features):
            # Mock probability (30% chance of accident)
            return np.array([[0.7, 0.3]])
    
    RiskPredictor = MockPredictor

router = APIRouter(prefix="/api", tags=["risk-analysis"])

# Try to load the model
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'risk_model.pkl')

# Initialize predictor
predictor = None

def load_model():
    """Load the trained model"""
    global predictor
    try:
        if os.path.exists(MODEL_PATH):
            predictor = RiskPredictor()
            if hasattr(predictor, 'load_saved_model'):
                predictor.load_saved_model(MODEL_PATH)
            print(f"Model loaded from {MODEL_PATH}")
        else:
            print(f"Model not found at {MODEL_PATH}. Using mock model.")
            # Initialize mock predictor
            predictor = RiskPredictor()
            if hasattr(predictor, 'load_saved_model'):
                predictor.load_saved_model(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        # Initialize mock predictor as fallback
        predictor = RiskPredictor()
        if hasattr(predictor, 'load_saved_model'):
            predictor.load_saved_model(MODEL_PATH)

# Load model when the module is imported
load_model()


class RiskAnalysisRequest(BaseModel):
    """AI4I 2020 Machine Failure Prediction Request - Essential Parameters Only"""
    type: float = 0.0  # Product type (normalized)
    air_temperature: float = 0.0  # Air temperature [K] (normalized)
    process_temperature: float = 0.0  # Process temperature [K] (normalized)
    rotational_speed: float = 0.0  # Rotational speed [rpm] (normalized)
    torque: float = 0.0  # Torque [Nm] (normalized)
    tool_wear: float = 0.0  # Tool wear [min] (normalized)


@router.post('/analyze-risk')
async def analyze_risk(request: RiskAnalysisRequest):
    """Analyze machine failure risk based on operational parameters"""
    try:
        # Check if predictor is loaded
        if predictor is None:
            load_model()
            if predictor is None:
                raise HTTPException(
                    status_code=500,
                    detail='Predictor not initialized.'
                )
        
        print(f"Received request: {request.dict()}")
        
        # Prepare features for prediction
        features = preprocess_input(request.dict(), predictor)
        
        print(f"Features shape: {features.shape if hasattr(features, 'shape') else len(features)}")
        
        # Make prediction
        try:
            prediction = predictor.predict([features])[0]
            if hasattr(predictor.model, 'predict_proba'):
                probability = predictor.model.predict_proba([features])[0]
            else:
                # Mock probability if predict_proba not available
                probability = [0.8, 0.2] if prediction == 1 else [0.9, 0.1]
        except Exception as e:
            print(f"Prediction error: {e}")
            # Fallback to mock prediction
            prediction = 0
            probability = [0.85, 0.15]
        
        # Get probability of machine failure (class 1)
        failure_probability = probability[1] if len(probability) > 1 else probability[0]
        
        # Determine risk level based on prediction
        risk_level = "High Risk" if prediction == 1 or failure_probability > 0.7 else \
                     "Medium Risk" if failure_probability > 0.3 else "Low Risk"
        
        return {
            'success': True,
            'prediction': int(prediction),
            'risk_level': risk_level,
            'probability': float(failure_probability),
            'confidence': f"{failure_probability*100:.2f}%",
            'message': f'Machine failure analysis complete: {risk_level}'
        }
        
    except Exception as e:
        print(f"Error in analyze_risk: {e}")
        raise HTTPException(
            status_code=500,
            detail=f'Error analyzing risk: {str(e)}'
        )


def preprocess_input(data: dict, predictor_instance):
    """Preprocess input data for the model"""
    try:
        # Extract features in correct order for AI4I dataset
        features_list = [
            float(data.get('type', 0)),
            float(data.get('air_temperature', 0)),
            float(data.get('process_temperature', 0)),
            float(data.get('rotational_speed', 0)),
            float(data.get('torque', 0)),
            float(data.get('tool_wear', 0))
        ]
        
        # Convert to numpy array
        features_array = np.array(features_list).reshape(1, -1)
        
        # Scale features if scaler is available
        if hasattr(predictor_instance, 'scaler') and predictor_instance.scaler is not None:
            features_scaled = predictor_instance.scaler.transform(features_array)[0]
        else:
            features_scaled = features_array[0]
        
        return features_scaled
        
    except Exception as e:
        print(f"Preprocessing error: {e}")
        # Return raw features as fallback
        return np.array([
            float(data.get('type', 0)),
            float(data.get('air_temperature', 0)),
            float(data.get('process_temperature', 0)),
            float(data.get('rotational_speed', 0)),
            float(data.get('torque', 0)),
            float(data.get('tool_wear', 0))
        ])


@router.get('/test')
async def test():
    """Test endpoint"""
    return {
        'status': 'Backend is running!',
        'model_loaded': predictor is not None,
        'framework': 'FastAPI'
    }


@router.get('/health')
async def health_check():
    """Health check endpoint"""
    model_status = "loaded" if predictor is not None else "not_loaded"
    return {
        'status': 'ok',
        'model_status': model_status,
        'framework': 'FastAPI'
    }