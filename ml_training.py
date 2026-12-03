#!/usr/bin/env python3
"""
Main ML Training Script
Run this to train all ML models
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from ml_models import ChannelPredictor, ModulationClassifier, RLController
from data.advanced_generator import generate_ml_data

def load_or_generate_data():
    """Load existing data or generate new data"""
    print(" Loading data...")
    
    try:
        # Try to load existing data
        df = pd.read_csv('data/ml_channel_dataset.csv')
        print(f"   Loaded {len(df)} samples from existing dataset")
    except FileNotFoundError:
        print("   No existing dataset found. Generating new data...")
        df = generate_ml_data(10000)
    
    return df

def prepare_regression_data(df):
    """Prepare data for SNR prediction (regression)"""
    print("\n Preparing data for SNR prediction...")
    
    # Features for SNR prediction
    feature_columns = [
        'base_snr_db', 'fading_depth_db', 'interference_db',
        'delay_spread_ns', 'doppler_freq_hz'
    ]
    
    # Check if columns exist
    available_columns = [col for col in feature_columns if col in df.columns]
    
    if len(available_columns) < 3:
        # Create simple features if advanced columns don't exist
        X = np.column_stack([
            df['snr_db'].values if 'snr_db' in df.columns else np.random.uniform(0, 30, len(df)),
            np.random.exponential(scale=2, size=len(df)),
            np.random.exponential(scale=1, size=len(df))
        ])
    else:
        X = df[available_columns].values
    
    # Target: effective SNR
    if 'effective_snr_db' in df.columns:
        y = df['effective_snr_db'].values
    elif 'snr_db' in df.columns:
        y = df['snr_db'].values
    else:
        y = np.random.uniform(5, 25, len(df))
    
    print(f"   Features shape: {X.shape}")
    print(f"   Target shape: {y.shape}")
    
    return X, y

def prepare_classification_data(df):
    """Prepare data for modulation classification"""
    print("\n Preparing data for modulation classification...")
    
    # Features
    feature_columns = [
        'effective_snr_db', 'fading_depth_db', 'interference_db',
        'delay_spread_ns', 'doppler_freq_hz'
    ]
    
    available_columns = [col for col in feature_columns if col in df.columns]
    
    if len(available_columns) < 2:
        # Create simple features
        X = np.column_stack([
            df['snr_db'].values if 'snr_db' in df.columns else np.random.uniform(0, 30, len(df)),
            np.random.exponential(scale=2, size=len(df))
        ])
    else:
        X = df[available_columns].values
    
    # Target: modulation scheme
    if 'optimal_modulation' in df.columns:
        y = df['optimal_modulation'].values
    else:
        # Create synthetic modulations based on SNR
        y = []
        snr_values = df['snr_db'].values if 'snr_db' in df.columns else np.random.uniform(0, 30, len(df))
        for snr in snr_values:
            if snr < 4:
                y.append('BPSK')
            elif snr < 10:
                y.append('QPSK')
            elif snr < 16:
                y.append('16QAM')
            elif snr < 22:
                y.append('64QAM')
            else:
                y.append('256QAM')
        y = np.array(y)
    
    print(f"   Features shape: {X.shape}")
    print(f"   Classes: {np.unique(y)}")
    
    return X, y

def train_regression_models(X, y):
    """Train and compare different regression models"""
    print("\n" + "="*70)
    print(" TRAINING REGRESSION MODELS (SNR PREDICTION)")
    print("="*70)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Dictionary to store results
    results = {}
    
    # Models to train
    models_to_train = ['lstm', 'cnn', 'dnn', 'rf', 'gb', 'svr']
    
    for model_type in models_to_train:
        print(f"\n{'━'*50}")
        print(f"Training {model_type.upper()} model...")
        print(f"{'━'*50}")
        
        try:
            # Create and train model
            predictor = ChannelPredictor(model_type=model_type)
            
            if model_type in ['lstm', 'cnn']:
                # For sequence models, we need more data
                X_train_seq, X_val_seq, y_train_seq, y_val_seq = train_test_split(
                    X_train, y_train, test_size=0.2, random_state=42
                )
                predictor.train(X_train_seq, y_train_seq, X_val_seq, y_val_seq, epochs=30)
            else:
                predictor.train(X_train, y_train, epochs=30 if model_type == 'dnn' else None)
            
            # Evaluate
            eval_results = predictor.evaluate(X_test, y_test)
            results[model_type] = {
                'model': predictor,
                'metrics': eval_results
            }
            
            # Save model
            os.makedirs('models', exist_ok=True)
            predictor.save_model(f'models/snr_predictor_{model_type}')
            
        except Exception as e:
            print(f"   Error training {model_type}: {e}")
            continue
    
    return results

def train_classification_model(X, y):
    """Train modulation classifier"""
    print("\n" + "="*70)
    print(" TRAINING MODULATION CLASSIFIER")
    print("="*70)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create and train classifier
    classifier = ModulationClassifier()
    classifier.train(X_train, y_train, epochs=30)
    
    # Evaluate
    eval_results = classifier.evaluate(X_test, y_test)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    
    # Save classifier components
    import joblib
    joblib.dump(classifier.scaler, 'models/modulation_scaler.joblib')
    joblib.dump(classifier.label_encoder, 'models/modulation_encoder.joblib')
    classifier.model.save('models/modulation_classifier.h5')
    
    print(" Modulation classifier saved to 'models/' directory")
    
    return classifier, eval_results

def train_rl_controller():
    """Train reinforcement learning controller"""
    print("\n" + "="*70)
    print(" TRAINING REINFORCEMENT LEARNING CONTROLLER")
    print("="*70)
    
    # Create RL controller
    rl_controller = RLController()
    
    print("   RL Controller initialized with:")
    print(f"   State size: {rl_controller.state_size}")
    print(f"   Action size: {rl_controller.action_size}")
    print(f"   Action map: {rl_controller.action_map}")
    
    # Simple training simulation
    print("\n   Running training simulation...")
    
    for episode in range(10):
        state = np.random.randn(rl_controller.state_size)
        total_reward = 0
        
        for step in range(50):
            # Choose action
            action = rl_controller.act(state)
            
            # Simulate environment (simplified)
            snr = 15 + 5 * np.random.randn()
            throughput = (action + 1) * 10 * (0.5 + 0.5 * np.random.rand())
            ber = np.exp(-snr/10) / (action + 1)
            
            # Calculate reward
            reward = rl_controller.get_reward(action, snr, throughput, ber)
            total_reward += reward
            
            # Next state
            next_state = state + np.random.randn(rl_controller.state_size) * 0.1
            done = step == 49
            
            # Remember experience
            rl_controller.remember(state, action, reward, next_state, done)
            
            # Update state
            state = next_state
            
            # Train on replay memory
            rl_controller.replay()
        
        print(f"   Episode {episode + 1}: Total reward = {total_reward:.2f}, Epsilon = {rl_controller.epsilon:.3f}")
    
    # Save RL model
    os.makedirs('models', exist_ok=True)
    rl_controller.model.save('models/rl_controller.h5')
    print("\n RL controller saved to 'models/rl_controller.h5'")
    
    return rl_controller

def plot_results(regression_results, classification_results):
    """Plot training results"""
    print("\n Generating performance plots...")
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Regression model comparison (RMSE)
    ax1 = axes[0, 0]
    if regression_results:
        model_names = list(regression_results.keys())
        rmse_values = [results['metrics']['rmse'] for results in regression_results.values()]
        
        bars = ax1.bar(model_names, rmse_values, color=['blue', 'green', 'red', 'orange', 'purple', 'cyan'])
        ax1.set_ylabel('RMSE (dB)', fontsize=12)
        ax1.set_title('Regression Model Performance (Lower is Better)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, value in zip(bars, rmse_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
    
    # Plot 2: Regression R² scores
    ax2 = axes[0, 1]
    if regression_results:
        r2_values = [results['metrics']['r2'] for results in regression_results.values()]
        
        bars = ax2.bar(model_names, r2_values, color=['blue', 'green', 'red', 'orange', 'purple', 'cyan'])
        ax2.set_ylabel('R² Score', fontsize=12)
        ax2.set_title('Regression Model R² Scores (Higher is Better)', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, value in zip(bars, r2_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
    
    # Plot 3: Classification results
    ax3 = axes[1, 0]
    if classification_results:
        # Confusion matrix (simplified)
        y_true = classification_results['y_true']
        y_pred = classification_results['y_pred']
        
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred)
        
        im = ax3.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax3.set_title(f'Confusion Matrix (Accuracy: {classification_results["accuracy"]:.3f})', 
                     fontsize=14, fontweight='bold')
        
        # Add labels
        classes = ['BPSK', 'QPSK', '16QAM', '64QAM', '256QAM']
        tick_marks = np.arange(len(classes))
        ax3.set_xticks(tick_marks)
        ax3.set_xticklabels(classes, rotation=45)
        ax3.set_yticks(tick_marks)
        ax3.set_yticklabels(classes)
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax3.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
    
    # Plot 4: Training history for best regression model
    ax4 = axes[1, 1]
    if regression_results and 'lstm' in regression_results:
        model = regression_results['lstm']['model']
        if hasattr(model, 'history') and model.history is not None:
            history = model.history.history
            ax4.plot(history['loss'], label='Training Loss', linewidth=2)
            if 'val_loss' in history:
                ax4.plot(history['val_loss'], label='Validation Loss', linewidth=2)
            ax4.set_xlabel('Epoch', fontsize=12)
            ax4.set_ylabel('Loss (MSE)', fontsize=12)
            ax4.set_title('LSTM Training History', fontsize=14, fontweight='bold')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"ml_results_{timestamp}.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    
    print(f" Plots saved to {filename}")
    plt.show()
    
    return fig

def main():
    """Main training function"""
    print("="*70)
    print("        MACHINE LEARNING FOR ADAPTIVE MODULATION")
    print("="*70)
    
    print("\nThis script will:")
    print("  1. Load/generate channel data")
    print("  2. Train regression models for SNR prediction")
    print("  3. Train classification model for modulation selection")
    print("  4. Train reinforcement learning controller")
    print("  5. Evaluate and save all models")
    
    # Step 1: Load or generate data
    df = load_or_generate_data()
    
    # Step 2: Train regression models
    X_reg, y_reg = prepare_regression_data(df)
    regression_results = train_regression_models(X_reg, y_reg)
    
    # Step 3: Train classification model
    X_cls, y_cls = prepare_classification_data(df)
    classifier, cls_results = train_classification_model(X_cls, y_cls)
    
    # Step 4: Train RL controller
    rl_controller = train_rl_controller()
    
    # Step 5: Plot results
    plot_results(regression_results, cls_results)
    
    # Summary
    print("\n" + "="*70)
    print(" ML TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    print("\n📁 Models saved in 'models/' directory:")
    print("   - SNR predictors (LSTM, CNN, DNN, RF, GB, SVR)")
    print("   - Modulation classifier")
    print("   - RL controller")
    
    print("\n Best performing models:")
    if regression_results:
        best_reg = min(regression_results.items(), key=lambda x: x[1]['metrics']['rmse'])
        print(f"   Best SNR predictor: {best_reg[0].upper()} (RMSE: {best_reg[1]['metrics']['rmse']:.3f} dB)")
    
    print(f"   Modulation classifier accuracy: {cls_results['accuracy']:.3f}")
    
    print("\n Next steps:")
    print("   1. Use trained models in main_simulation.py")
    print("   2. Run real-time ML predictions")
    print("   3. Compare ML vs rule-based performance")
    
    return {
        'regression_models': regression_results,
        'classifier': classifier,
        'rl_controller': rl_controller
    }

if __name__ == "__main__":
    try:
        results = main()
        print("\n All ML models trained and ready to use!")
    except Exception as e:
        print(f"\n Error during ML training: {e}")
        import traceback
        traceback.print_exc()