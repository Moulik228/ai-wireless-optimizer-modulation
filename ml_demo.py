#!/usr/bin/env python3
"""
Demo of ML models for adaptive modulation
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Import ML models
from src.ml_models import ChannelPredictor, ModulationClassifier
from data.advanced_generator import AdvancedDataGenerator

def demo_snr_prediction():
    """Demonstrate SNR prediction with different models"""
    print("\n" + "="*70)
    print("🔮 DEMO: SNR PREDICTION WITH ML MODELS")
    print("="*70)
    
    # Generate sample data
    generator = AdvancedDataGenerator(num_samples=1000)
    df = generator.generate_dataset()
    
    # Prepare features
    X = df[['base_snr_db', 'fading_depth_db', 'interference_db']].values
    y = df['effective_snr_db'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Test different models
    models = ['lstm', 'dnn', 'rf']
    predictions = {}
    
    for model_type in models:
        print(f"\n Testing {model_type.upper()} model...")
        
        try:
            # Create and train model
            predictor = ChannelPredictor(model_type=model_type)
            
            if model_type == 'lstm':
                # Need more data for LSTM
                X_train_seq, X_val_seq, y_train_seq, y_val_seq = train_test_split(
                    X_train, y_train, test_size=0.2, random_state=42
                )
                predictor.train(X_train_seq, y_train_seq, X_val_seq, y_val_seq, epochs=20, verbose=0)
            else:
                predictor.train(X_train, y_train, epochs=20 if model_type == 'dnn' else None)
            
            # Make predictions
            y_pred = predictor.predict(X_test)
            predictions[model_type] = y_pred
            
            # Calculate error
            if model_type == 'lstm':
                # LSTM predictions are for sequence, need to align
                y_true_aligned = y_test[predictor.sequence_length:]
                if len(y_pred) > len(y_true_aligned):
                    y_pred = y_pred[:len(y_true_aligned)]
                mae = np.mean(np.abs(y_true_aligned - y_pred))
            else:
                mae = np.mean(np.abs(y_test - y_pred))
            
            print(f"   Mean Absolute Error: {mae:.3f} dB")
            
        except Exception as e:
            print(f"   Error: {e}")
            continue
    
    # Plot predictions
    if predictions:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot 1: True vs Predicted SNR
        ax1 = axes[0, 0]
        sample_indices = np.arange(min(50, len(y_test)))
        
        for model_type, y_pred in predictions.items():
            if model_type == 'lstm':
                y_plot = y_pred[:50] if len(y_pred) >= 50 else y_pred
                x_plot = sample_indices[:len(y_plot)]
                ax1.plot(x_plot, y_plot, 'o-', label=f'{model_type.upper()}', alpha=0.7)
            else:
                ax1.plot(sample_indices, y_pred[:50], 'o-', label=f'{model_type.upper()}', alpha=0.7)
        
        ax1.plot(sample_indices, y_test[:50], 'k-', linewidth=2, label='True SNR')
        ax1.set_xlabel('Sample Index')
        ax1.set_ylabel('SNR (dB)')
        ax1.set_title('ML Predictions vs True SNR')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Prediction error distribution
        ax2 = axes[0, 1]
        errors = []
        labels = []
        
        for model_type, y_pred in predictions.items():
            if model_type == 'lstm':
                y_true_aligned = y_test[predictor.sequence_length:]
                if len(y_pred) > len(y_true_aligned):
                    y_pred = y_pred[:len(y_true_aligned)]
                error = y_true_aligned - y_pred
            else:
                error = y_test - y_pred
            
            errors.append(error)
            labels.append(model_type.upper())
            
            # Plot histogram
            ax2.hist(error, bins=20, alpha=0.5, label=f'{model_type.upper()} (MAE: {np.mean(np.abs(error)):.2f} dB)')
        
        ax2.axvline(x=0, color='k', linestyle='--', alpha=0.5)
        ax2.set_xlabel('Prediction Error (dB)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Prediction Error Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Modulation based on predicted SNR
        ax3 = axes[1, 0]
        
        # Simulate adaptive modulation
        snr_values = np.linspace(0, 30, 100)
        modulations = []
        for snr in snr_values:
            if snr < 4:
                mod = 'BPSK'
            elif snr < 10:
                mod = 'QPSK'
            elif snr < 16:
                mod = '16QAM'
            elif snr < 22:
                mod = '64QAM'
            else:
                mod = '256QAM'
            modulations.append(mod)
        
        # Convert to numeric for plotting
        mod_map = {'BPSK': 1, 'QPSK': 2, '16QAM': 3, '64QAM': 4, '256QAM': 5}
        mod_numeric = [mod_map[m] for m in modulations]
        
        ax3.plot(snr_values, mod_numeric, 'r-', linewidth=2)
        ax3.set_xlabel('SNR (dB)')
        ax3.set_ylabel('Modulation Scheme')
        ax3.set_yticks(list(mod_map.values()))
        ax3.set_yticklabels(list(mod_map.keys()))
        ax3.set_title('Adaptive Modulation Thresholds')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Show prediction intervals
        ax4 = axes[1, 1]
        
        # Use RF model for confidence intervals
        if 'rf' in predictions:
            from sklearn.ensemble import RandomForestRegressor
            
            # Train RF model for confidence
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_train, y_train)
            
            # Get predictions with confidence
            all_predictions = []
            for estimator in rf.estimators_:
                all_predictions.append(estimator.predict(X_test[:20]))
            all_predictions = np.array(all_predictions)
            
            mean_pred = np.mean(all_predictions, axis=0)
            std_pred = np.std(all_predictions, axis=0)
            
            x_vals = np.arange(len(mean_pred))
            ax4.plot(x_vals, mean_pred, 'b-', label='Mean Prediction', linewidth=2)
            ax4.fill_between(x_vals, mean_pred - std_pred, mean_pred + std_pred,
                           alpha=0.3, color='blue', label='±1 Std Dev')
            ax4.plot(x_vals, y_test[:20], 'ro', label='True Values', alpha=0.7)
            
            ax4.set_xlabel('Sample Index')
            ax4.set_ylabel('SNR (dB)')
            ax4.set_title('Prediction with Confidence Intervals (Random Forest)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('ml_prediction_demo.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\n Demo plot saved to 'ml_prediction_demo.png'")

def demo_modulation_classification():
    """Demonstrate modulation classification"""
    print("\n" + "="*70)
    print(" DEMO: MODULATION CLASSIFICATION")
    print("="*70)
    
    # Generate data
    generator = AdvancedDataGenerator(num_samples=500)
    df = generator.generate_dataset()
    
    # Prepare data
    X = df[['effective_snr_db', 'interference_db']].values
    y = df['optimal_modulation'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train classifier
    print("\nTraining modulation classifier...")
    classifier = ModulationClassifier()
    classifier.train(X_train, y_train, epochs=20)
    
    # Evaluate
    results = classifier.evaluate(X_test, y_test)
    
    # Make predictions
    predictions, probabilities = classifier.predict(X_test[:10])
    
    print("\n📋 Sample Predictions:")
    print("-" * 50)
    print(f"{'True':<10} {'Predicted':<10} {'Confidence':<10}")
    print("-" * 50)
    
    for i in range(min(10, len(predictions))):
        true_mod = y_test[i]
        pred_mod = predictions[i]
        confidence = np.max(probabilities[i])
        
        status = "✓" if true_mod == pred_mod else "✗"
        print(f"{status} {true_mod:<9} {pred_mod:<10} {confidence:.3f}")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Decision boundaries
    ax1 = axes[0]
    
    # Create mesh grid
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.5),
                        np.arange(y_min, y_max, 0.5))
    
    # Predict for each point
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z, _ = classifier.predict(grid_points)
    
    # Convert to numeric for coloring
    mod_map = {'BPSK': 0, 'QPSK': 1, '16QAM': 2, '64QAM': 3, '256QAM': 4}
    Z_numeric = np.array([mod_map[z] for z in Z])
    Z_numeric = Z_numeric.reshape(xx.shape)
    
    # Plot decision boundaries
    contour = ax1.contourf(xx, yy, Z_numeric, alpha=0.3, cmap='viridis')
    
    # Plot training points
    for mod in np.unique(y_train):
        indices = y_train == mod
        ax1.scatter(X_train[indices, 0], X_train[indices, 1], 
                   label=mod, alpha=0.7, s=30)
    
    ax1.set_xlabel('SNR (dB)')
    ax1.set_ylabel('Interference (dB)')
    ax1.set_title('Modulation Classification Decision Boundaries')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Confidence scores
    ax2 = axes[1]
    
    # Get confidence scores for each class
    sample_index = 0
    mod_labels = ['BPSK', 'QPSK', '16QAM', '64QAM', '256QAM']
    confidence_scores = probabilities[sample_index]
    
    bars = ax2.bar(mod_labels, confidence_scores, color=['blue', 'green', 'orange', 'red', 'purple'])
    ax2.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='50% Confidence')
    ax2.set_xlabel('Modulation Scheme')
    ax2.set_ylabel('Confidence Score')
    ax2.set_title(f'Classification Confidence for SNR={X_test[sample_index, 0]:.1f}dB')
    ax2.set_ylim(0, 1.1)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Highlight predicted class
    predicted_idx = np.argmax(confidence_scores)
    bars[predicted_idx].set_edgecolor('black')
    bars[predicted_idx].set_linewidth(2)
    
    plt.tight_layout()
    plt.savefig('modulation_classification_demo.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n Classification demo saved to 'modulation_classification_demo.png'")

def main():
    """Main demo function"""
    print("="*70)
    print("        ML MODELS DEMONSTRATION")
    print("="*70)
    
    print("\nThis demo will show:")
    print("  1. SNR prediction with different ML models")
    print("  2. Modulation classification")
    print("  3. Real-time adaptive modulation with ML")
    
    while True:
        print("\n" + "-"*70)
        print("DEMO MENU:")
        print("  1. SNR Prediction Demo")
        print("  2. Modulation Classification Demo")
        print("  3. Exit")
        
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == '1':
            demo_snr_prediction()
        elif choice == '2':
            demo_modulation_classification()
        elif choice == '3':
            print("\n Exiting demo...")
            break
        else:
            print(" Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()