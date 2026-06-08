import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "data", "cleaned_dataset_traffic_accident_prediction.csv")
OLLAMA_MODEL = "llama3"