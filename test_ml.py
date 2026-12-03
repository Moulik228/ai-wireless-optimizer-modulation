# test_ml.py
print("Testing ML setup...")

try:
    import numpy as np
    import tensorflow as tf
    from sklearn.ensemble import RandomForestRegressor
    print(" All ML packages imported successfully!")
    
    # Test ML models import
    from src.ml_models import ChannelPredictor
    print(" ML models imported successfully!")
    
    # Test data generator
    from data.advanced_generator import AdvancedDataGenerator
    print(" Data generator imported successfully!")
    
    print("\n ML setup is ready!")
    
except ImportError as e:
    print(f" Import error: {e}")
    print("\nInstall missing packages:")
    print("pip install scikit-learn tensorflow")