"""
Machine Learning Models for Channel Prediction and Adaptive Modulation
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class ChannelPredictor:
    """
    ML models for predicting channel SNR and optimal modulation
    """
    
    def __init__(self, model_type='lstm', sequence_length=10):
        """
        Initialize the predictor
        
        Args:
            model_type: 'lstm', 'cnn', 'rf' (random forest), 'gb' (gradient boosting), 'svr'
            sequence_length: Number of time steps for sequence models
        """
        self.model_type = model_type
        self.sequence_length = sequence_length
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        self.history = None
        
        print(f" Initialized {model_type.upper()} predictor")
    
    def prepare_sequences(self, X, y):
        """
        Prepare sequences for LSTM/CNN models
        """
        X_seq, y_seq = [], []
        for i in range(len(X) - self.sequence_length):
            X_seq.append(X[i:i + self.sequence_length])
            y_seq.append(y[i + self.sequence_length])
        return np.array(X_seq), np.array(y_seq)
    
    def build_lstm_model(self, input_shape):
        """Build LSTM model for time series prediction"""
        model = keras.Sequential([
            layers.LSTM(64, return_sequences=True, input_shape=input_shape,
                       activation='relu'),
            layers.Dropout(0.2),
            layers.LSTM(32, return_sequences=False, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1)  # Predict SNR
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def build_cnn_model(self, input_shape):
        """Build 1D CNN model for time series prediction"""
        model = keras.Sequential([
            layers.Conv1D(64, 3, activation='relu', input_shape=input_shape),
            layers.MaxPooling1D(2),
            layers.Conv1D(32, 3, activation='relu'),
            layers.MaxPooling1D(2),
            layers.Flatten(),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1)
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def build_dnn_model(self, input_shape):
        """Build Deep Neural Network for prediction"""
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(input_shape,)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(16, activation='relu'),
            layers.Dense(1)
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=50, batch_size=32, verbose=1):
        """
        Train the ML model
        
        Returns:
            Training history
        """
        print(f"\n Training {self.model_type.upper()} model...")
        
        # Scale features
        X_train_scaled = self.scaler_x.fit_transform(X_train)
        
        if self.model_type in ['lstm', 'cnn']:
            # Prepare sequences
            X_train_seq, y_train_seq = self.prepare_sequences(X_train_scaled, y_train)
            
            if X_val is not None and y_val is not None:
                X_val_scaled = self.scaler_x.transform(X_val)
                X_val_seq, y_val_seq = self.prepare_sequences(X_val_scaled, y_val)
                validation_data = (X_val_seq, y_val_seq)
            else:
                validation_data = None
            
            # Scale target
            y_train_scaled = self.scaler_y.fit_transform(y_train_seq.reshape(-1, 1))
            
            # Build model
            input_shape = (self.sequence_length, X_train.shape[1])
            if self.model_type == 'lstm':
                self.model = self.build_lstm_model(input_shape)
            else:  # cnn
                self.model = self.build_cnn_model(input_shape)
            
            # Early stopping callback
            early_stopping = callbacks.EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=10,
                restore_best_weights=True
            )
            
            # Train model
            self.history = self.model.fit(
                X_train_seq, y_train_scaled,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=validation_data,
                callbacks=[early_stopping],
                verbose=verbose
            )
            
        elif self.model_type == 'dnn':
            # Scale target
            y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1))
            
            if X_val is not None and y_val is not None:
                X_val_scaled = self.scaler_x.transform(X_val)
                y_val_scaled = self.scaler_y.transform(y_val.reshape(-1, 1))
                validation_data = (X_val_scaled, y_val_scaled)
            else:
                validation_data = None
            
            # Build DNN model
            self.model = self.build_dnn_model(X_train.shape[1])
            
            # Train
            self.history = self.model.fit(
                X_train_scaled, y_train_scaled,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=validation_data,
                verbose=verbose
            )
            
        else:  # Traditional ML models
            # Scale target
            y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1))
            
            if self.model_type == 'rf':
                self.model = RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42
                )
            elif self.model_type == 'gb':
                self.model = GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=5,
                    random_state=42
                )
            elif self.model_type == 'svr':
                self.model = SVR(kernel='rbf', C=100, gamma=0.1)
            else:
                raise ValueError(f"Unknown model type: {self.model_type}")
            
            self.model.fit(X_train_scaled, y_train_scaled.ravel())
        
        print(" Training completed!")
        return self.history
    
    def predict(self, X):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        X_scaled = self.scaler_x.transform(X)
        
        if self.model_type in ['lstm', 'cnn']:
            # Prepare sequence if enough data
            if len(X_scaled) >= self.sequence_length:
                X_seq = X_scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
                y_pred_scaled = self.model.predict(X_seq, verbose=0)
                y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
                return y_pred[0][0]
            else:
                return np.nan
        
        elif self.model_type == 'dnn':
            y_pred_scaled = self.model.predict(X_scaled, verbose=0)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
            return y_pred.flatten()
        
        else:  # Traditional ML
            y_pred_scaled = self.model.predict(X_scaled)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))
            return y_pred.flatten()
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        print(f"\n Evaluating {self.model_type.upper()} model...")
        
        # Make predictions
        if self.model_type in ['lstm', 'cnn']:
            # Prepare test sequences
            X_test_scaled = self.scaler_x.transform(X_test)
            X_test_seq, y_test_seq = self.prepare_sequences(X_test_scaled, y_test)
            
            # Predict
            y_pred_scaled = self.model.predict(X_test_seq, verbose=0)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
            
            # For evaluation, we need to align with original y_test
            y_true = y_test[self.sequence_length:]
            
        else:
            X_test_scaled = self.scaler_x.transform(X_test)
            y_pred_scaled = self.model.predict(X_test_scaled)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))
            y_true = y_test
        
        # Calculate metrics
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        print(f"   Mean Squared Error (MSE): {mse:.4f}")
        print(f"   Root Mean Squared Error (RMSE): {rmse:.4f}")
        print(f"   Mean Absolute Error (MAE): {mae:.4f}")
        print(f"   R² Score: {r2:.4f}")
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'y_true': y_true,
            'y_pred': y_pred.flatten()
        }
    
    def save_model(self, filepath):
        """Save model and scalers"""
        if self.model_type in ['lstm', 'cnn', 'dnn']:
            self.model.save(filepath + '.h5')
        else:
            joblib.dump(self.model, filepath + '.joblib')
        
        joblib.dump(self.scaler_x, filepath + '_scaler_x.joblib')
        joblib.dump(self.scaler_y, filepath + '_scaler_y.joblib')
        print(f" Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model and scalers"""
        if self.model_type in ['lstm', 'cnn', 'dnn']:
            self.model = keras.models.load_model(filepath + '.h5')
        else:
            self.model = joblib.load(filepath + '.joblib')
        
        self.scaler_x = joblib.load(filepath + '_scaler_x.joblib')
        self.scaler_y = joblib.load(filepath + '_scaler_y.joblib')
        print(f" Model loaded from {filepath}")


class ModulationClassifier:
    """
    Classification model for predicting optimal modulation scheme
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.class_names = ['BPSK', 'QPSK', '16QAM', '64QAM', '256QAM']
    
    def build_model(self, input_shape):
        """Build neural network classifier"""
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(input_shape,)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(16, activation='relu'),
            layers.Dense(5, activation='softmax')  # 5 modulation schemes
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=32):
        """Train the classifier"""
        print("\n Training Modulation Classifier...")
        
        # Encode labels
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_val_encoded = self.label_encoder.transform(y_val)
            validation_data = (X_val_scaled, y_val_encoded)
        else:
            validation_data = None
        
        # Build and train model
        self.model = self.build_model(X_train.shape[1])
        
        early_stopping = callbacks.EarlyStopping(
            monitor='val_accuracy' if validation_data else 'accuracy',
            patience=10,
            restore_best_weights=True
        )
        
        history = self.model.fit(
            X_train_scaled, y_train_encoded,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=[early_stopping],
            verbose=1
        )
        
        print(" Classification model trained!")
        return history
    
    def predict(self, X):
        """Predict modulation scheme"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        predicted_modulations = self.label_encoder.inverse_transform(predicted_classes)
        
        return predicted_modulations, predictions
    
    def evaluate(self, X_test, y_test):
        """Evaluate classifier"""
        print("\n Evaluating Modulation Classifier...")
        
        X_test_scaled = self.scaler.transform(X_test)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        loss, accuracy = self.model.evaluate(X_test_scaled, y_test_encoded, verbose=0)
        
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   Loss: {loss:.4f}")
        
        # Get predictions for confusion matrix
        predictions = self.model.predict(X_test_scaled, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        
        return {
            'accuracy': accuracy,
            'loss': loss,
            'y_true': y_test_encoded,
            'y_pred': predicted_classes
        }


class RLController:
    """
    Reinforcement Learning controller for adaptive modulation
    """
    
    def __init__(self, state_size=5, action_size=5):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = 0.001
        self.gamma = 0.95  # Discount factor
        self.epsilon = 1.0  # Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        # Simple Q-network
        self.model = self.build_q_network()
        self.target_model = self.build_q_network()
        self.update_target_model()
        
        # Memory for experience replay
        self.memory = []
        self.memory_size = 2000
        self.batch_size = 32
        
        # Action mapping
        self.action_map = {
            0: 'BPSK',
            1: 'QPSK',
            2: '16QAM',
            3: '64QAM',
            4: '256QAM'
        }
    
    def build_q_network(self):
        """Build Deep Q-Network"""
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(self.state_size,)),
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(self.action_size, activation='linear')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse'
        )
        
        return model
    
    def update_target_model(self):
        """Update target model weights"""
        self.target_model.set_weights(self.model.get_weights())
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in memory"""
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        """Choose action using epsilon-greedy policy"""
        if np.random.rand() <= self.epsilon:
            return np.random.randint(self.action_size)
        
        state = np.reshape(state, [1, self.state_size])
        q_values = self.model.predict(state, verbose=0)
        return np.argmax(q_values[0])
    
    def replay(self):
        """Train on random samples from memory"""
        if len(self.memory) < self.batch_size:
            return
        
        # Sample random batch
        batch = np.random.choice(len(self.memory), self.batch_size, replace=False)
        
        states = []
        targets = []
        
        for i in batch:
            state, action, reward, next_state, done = self.memory[i]
            
            state = np.reshape(state, [1, self.state_size])
            next_state = np.reshape(next_state, [1, self.state_size])
            
            # Predict Q-values
            target = self.model.predict(state, verbose=0)[0]
            
            if done:
                target[action] = reward
            else:
                # Q-learning update
                q_future = np.max(self.target_model.predict(next_state, verbose=0)[0])
                target[action] = reward + self.gamma * q_future
            
            states.append(state[0])
            targets.append(target)
        
        # Train model
        states = np.array(states)
        targets = np.array(targets)
        
        self.model.fit(states, targets, epochs=1, verbose=0)
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def get_reward(self, action, snr, throughput, ber, target_ber=1e-3):
        """Calculate reward for RL agent"""
        # Reward for high throughput
        throughput_reward = throughput / 50.0  # Normalize
        
        # Penalty for high BER
        if ber > target_ber:
            ber_penalty = -10.0
        else:
            ber_penalty = 0.0
        
        # Penalty for frequent switching (simplified)
        switching_penalty = -0.5
        
        # Reward for using appropriate modulation for SNR
        snr_thresholds = [0, 4, 10, 16, 22]
        if snr >= snr_thresholds[action]:
            snr_reward = 1.0
        else:
            snr_reward = -5.0
        
        total_reward = throughput_reward + ber_penalty + switching_penalty + snr_reward
        
        return total_reward