import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

class RiskPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        
    def load_data(self, filepath='data/ai4i2020_preprocessed_500.csv'):
        """Load and preprocess data"""
        try:
            df = pd.read_csv(filepath)
            print(f"✅ Loaded {len(df)} records from {filepath}")
            return df
        except FileNotFoundError:
            print(f"⚠️ Dataset not found at {filepath}. Using sample data.")
            return self.create_sample_data()
    
    def create_sample_data(self):
        """Create sample data for development - AI4I 2020 Machine Failure Dataset"""
        np.random.seed(42)
        n_samples = 500
        
        # Normalized features from AI4I 2020 dataset - Essential parameters only
        data = {
            'Type': np.random.uniform(-2, 2, n_samples),  # Product type
            'Air temperature [K]': np.random.uniform(-2, 2, n_samples),  # Normalized
            'Process temperature [K]': np.random.uniform(-2, 2, n_samples),  # Normalized
            'Rotational speed [rpm]': np.random.uniform(-2, 2, n_samples),  # Normalized
            'Torque [Nm]': np.random.uniform(-2, 2, n_samples),  # Normalized
            'Tool wear [min]': np.random.uniform(-2, 2, n_samples),  # Normalized
            'Machine failure': np.random.binomial(1, 0.2, n_samples)  # 20% failure rate
        }
        
        df = pd.DataFrame(data)
        print(f"✅ Created {len(df)} sample records (AI4I 2020)")
        return df
    
    def preprocess_data(self, df):
        """Preprocess the data for training"""
        # Separate features and target
        X = df.drop('Machine failure', axis=1)
        y = df['Machine failure']
        
        # Store feature columns for later use
        self.feature_columns = X.columns.tolist()
        
        # Scale numerical features (all features are numerical in AI4I dataset)
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
        
        return X, y
    
    def train_model(self, X, y):
        """Train the Random Forest model"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print(f"✅ Training Accuracy: {train_score:.4f}")
        print(f"✅ Testing Accuracy: {test_score:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n🔝 Top 5 important features:")
        print(feature_importance.head())
        
        return X_test, y_test
    
    def save_model(self, path='models/risk_model.pkl'):
        """Save the trained model and preprocessing objects"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save model and preprocessing objects
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }, path)
        print(f"✅ Model saved to {path}")
    
    def load_saved_model(self, path='models/risk_model.pkl'):
        """Load a saved model"""
        try:
            saved_data = joblib.load(path)
            self.model = saved_data['model']
            self.scaler = saved_data['scaler']
            self.label_encoders = saved_data['label_encoders']
            self.feature_columns = saved_data['feature_columns']
            print(f"✅ Model loaded from {path}")
            print(f"   - Model type: {type(self.model).__name__}")
            print(f"   - Features: {len(self.feature_columns)}")
            print(f"   - Scaler: {'Loaded' if self.scaler else 'None'}")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False

def train_and_save_model():
    """Train and save the model"""
    print("🤖 Starting model training...")
    predictor = RiskPredictor()
    
    # Load data
    print("📊 Loading data...")
    df = predictor.load_data()
    
    # Preprocess
    print("🔧 Preprocessing data...")
    X, y = predictor.preprocess_data(df)
    
    # Train
    print("🎯 Training model...")
    predictor.train_model(X, y)
    
    # Save
    print("💾 Saving model...")
    predictor.save_model()
    
    print("✅ Model training complete!")

if __name__ == "__main__":
    train_and_save_model()