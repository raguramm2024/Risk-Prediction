import pandas as pd
import numpy as np
import os

def generate_sample_tep_data(n_samples=1000):
    """Generate sample TEP data if real dataset unavailable"""
    np.random.seed(42)
    time = np.arange(n_samples)
    
    # Simulate fault after sample 160
    fault_start = 160
    pressure_base = 2900
    temp_base = 85
    
    pressure = np.full(n_samples, pressure_base)
    temp = np.full(n_samples, temp_base)
    
    # Fault 1: A/C Feed ratio → pressure drift
    pressure[fault_start:] += np.cumsum(np.random.normal(2, 1, n_samples-fault_start))
    temp[fault_start:] += np.cumsum(np.random.normal(0.5, 0.2, n_samples-fault_start))
    
    df = pd.DataFrame({
        'time': time,
        'X11': pressure,  # Reactor pressure
        'X9': temp,       # Reactor temperature  
        'X2': np.random.normal(1.5, 0.1, n_samples),  # A/C Feed
        'X16': np.random.normal(0.7, 0.05, n_samples) # Cooling valve
    })
    
    df.to_csv("data/tep_sample.csv", index=False)
    return df
