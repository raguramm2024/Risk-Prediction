#!/bin/bash

echo "🚀 Starting Accident Risk Escalation Simulator Backend..."
echo "========================================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Check Python version
echo -e "${BLUE}📦 Checking Python version...${NC}"
python --version

# Activate virtual environment
if [ -d "venv" ]; then
    echo -e "${GREEN}✅ Activating virtual environment...${NC}"
    source venv/bin/activate
else
    echo -e "${YELLOW}⚠️ Virtual environment not found. Creating one...${NC}"
    python -m venv venv
    source venv/bin/activate
    
    # Upgrade pip
    pip install --upgrade pip
fi

# Install requirements
echo -e "${BLUE}📦 Installing/updating requirements...${NC}"
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
else
    echo -e "${YELLOW}⚠️ requirements.txt not found, installing basic packages...${NC}"
    pip install fastapi uvicorn pydantic scikit-learn pandas numpy joblib python-multipart
fi

# Check if model exists, create mock if not
if [ ! -f "models/risk_model.pkl" ]; then
    echo -e "${YELLOW}⚠️ No trained model found. Creating mock model for development...${NC}"
    mkdir -p models
    python -c "
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import os

print('🤖 Creating mock ML model...')
# Create a mock model for development
model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=10)
scaler = StandardScaler()

# Fit with realistic dummy data
np.random.seed(42)
n_samples = 200
dummy_data = np.column_stack([
    np.random.randint(0, 10, n_samples),  # weather
    np.random.randint(0, 10, n_samples),  # road_type
    np.random.randint(0, 24, n_samples),  # time_of_day
    np.random.rand(n_samples) * 10,       # traffic_density
    np.random.randint(20, 130, n_samples), # speed_limit
    np.random.randint(0, 100, n_samples), # number_of_vehicles
    np.random.rand(n_samples) * 10,       # driver_alcohol
    np.random.randint(0, 10, n_samples),  # road_condition
    np.random.randint(0, 10, n_samples),  # vehicle_type
    np.random.randint(18, 80, n_samples), # driver_age
    np.random.randint(0, 70, n_samples),  # driver_experience
    np.random.randint(0, 10, n_samples)   # road_light_condition
])

scaler.fit(dummy_data)
dummy_target = np.random.binomial(1, 0.3, n_samples)  # 30% chance of accident
model.fit(dummy_data, dummy_target)

# Save model
save_data = {
    'model': model,
    'scaler': scaler,
    'label_encoders': {},
    'feature_columns': [
        'weather', 'road_type', 'time_of_day', 'traffic_density',
        'speed_limit', 'number_of_vehicles', 'driver_alcohol',
        'road_condition', 'vehicle_type', 'driver_age',
        'driver_experience', 'road_light_condition'
    ]
}

os.makedirs('models', exist_ok=True)
joblib.dump(save_data, 'models/risk_model.pkl')
print(f'✅ Mock model created at models/risk_model.pkl')
print(f'   - Samples: {n_samples}')
print(f'   - Features: {dummy_data.shape[1]}')
print(f'   - Accident rate: {(dummy_target.sum()/len(dummy_target)*100):.1f}%')
"
fi

# Create necessary directories
mkdir -p logs
mkdir -p data/processed

# Check backend structure
echo -e "${BLUE}📁 Checking project structure...${NC}"
if [ ! -f "app/main.py" ] || [ ! -d "api" ]; then
    echo -e "${RED}❌ Error: Backend structure incorrect!${NC}"
    echo "Expected structure:"
    echo "  ├── api/"
    echo "  │   └── routes.py"
    echo "  ├── app/"
    echo "  │   └── main.py"
    echo "  └── ..."
    exit 1
fi

# Display connection info
echo -e "\n${GREEN}✅ Backend ready to start!${NC}"
echo -e "${BLUE}🔗 Connection URLs:${NC}"
echo -e "  🌐 Main API:    http://localhost:5000"
echo -e "  📚 Documentation: http://localhost:5000/docs"
echo -e "  🩺 Health Check: http://localhost:5000/health"
echo -e "  🚗 Risk Analysis: http://localhost:5000/api/analyze-risk"
echo -e "\n${YELLOW}⚠️  Press Ctrl+C to stop the server${NC}"

# Start the FastAPI server
echo -e "\n${BLUE}🚀 Starting FastAPI server...${NC}"

# Run with detailed logging
echo -e "\n${BLUE}Running uvicorn...${NC}"
uvicorn app.main:app --host 0.0.0.0 --port 5000 --reload --log-level info