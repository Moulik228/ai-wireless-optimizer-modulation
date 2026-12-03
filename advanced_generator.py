"""
Advanced data generator for ML training
"""

import numpy as np
import pandas as pd
from scipy import signal
import os

class AdvancedDataGenerator:
    """Generate realistic channel data for ML training"""
    
    def __init__(self, num_samples=10000, seed=42):
        self.num_samples = num_samples
        np.random.seed(seed)
        
    def generate_rayleigh_channel(self, length):
        """Generate Rayleigh fading channel"""
        # Complex Gaussian for Rayleigh
        real = np.random.randn(length)
        imag = np.random.randn(length)
        h = real + 1j * imag
        
        # Apply Doppler filter
        doppler_freq = np.random.uniform(10, 200)
        fs = 1000
        b = signal.firwin(101, doppler_freq/fs*2)
        h_faded = signal.lfilter(b, 1, h)
        
        return np.abs(h_faded)
    
    def generate_rician_channel(self, length, k_factor=3):
        """Generate Rician fading channel"""
        t = np.arange(length) / 1000
        
        # Line of sight component
        doppler = np.random.uniform(10, 200)
        los = np.sqrt(k_factor/(k_factor+1)) * np.exp(1j*2*np.pi*doppler*t)
        
        # Scattered component
        scattered = np.sqrt(1/(k_factor+1)) * (np.random.randn(length) + 1j*np.random.randn(length))
        
        return np.abs(los + scattered)
    
    def get_optimal_modulation(self, snr_db):
        """Determine optimal modulation with realistic thresholds"""
        if snr_db < 4:
            return 'BPSK', 1.0
        elif snr_db < 10:
            return 'QPSK', 2.0
        elif snr_db < 16:
            return '16QAM', 4.0
        elif snr_db < 22:
            return '64QAM', 6.0
        else:
            return '256QAM', 8.0
    
    def generate_dataset(self):
        """Generate comprehensive dataset for ML training"""
        print(f"Generating {self.num_samples} advanced channel samples...")
        
        data = []
        
        for i in range(self.num_samples):
            # Random channel type
            channel_type = np.random.choice(['rayleigh', 'rician', 'awgn'])
            
            # Base parameters
            base_snr = np.random.uniform(5, 30)
            
            # Generate fading based on channel type
            if channel_type == 'rayleigh':
                fading = self.generate_rayleigh_channel(1)[0]
                snr = base_snr - 20 * np.log10(fading + 1e-10)
                fading_depth = np.random.uniform(10, 30)
                
            elif channel_type == 'rician':
                k = np.random.uniform(1, 10)
                fading = self.generate_rician_channel(1, k)[0]
                snr = base_snr - 15 * np.log10(fading + 1e-10)
                fading_depth = np.random.uniform(5, 20)
                
            else:  # AWGN
                fading = 1.0
                snr = base_snr
                fading_depth = 0
            
            # Add interference
            interference = np.random.exponential(scale=2)
            snr_effective = snr - interference
            
            # Delay spread and Doppler
            delay_spread = np.random.exponential(scale=50)
            doppler_freq = np.random.uniform(10, 200)
            
            # Determine optimal modulation
            optimal_mod, spectral_eff = self.get_optimal_modulation(snr_effective)
            
            # Calculate approximate BER
            snr_linear = 10**(snr_effective/10)
            if optimal_mod == 'BPSK':
                ber = 0.5 * np.exp(-snr_linear)
            elif optimal_mod == 'QPSK':
                ber = 0.5 * np.exp(-snr_linear/2)
            elif optimal_mod == '16QAM':
                ber = 1.5 * np.exp(-snr_linear/5)
            elif optimal_mod == '64QAM':
                ber = (7/12) * np.exp(-snr_linear/21)
            else:  # 256QAM
                ber = (15/32) * np.exp(-snr_linear/85)
            
            ber = max(ber, 1e-10)
            
            # Calculate throughput
            bandwidth = 10e6
            efficiency = 0.8
            throughput = spectral_eff * bandwidth * efficiency / 1e6
            
            data.append({
                'sample_id': i,
                'channel_type': channel_type,
                'base_snr_db': base_snr,
                'effective_snr_db': snr_effective,
                'fading_depth_db': fading_depth,
                'interference_db': interference,
                'delay_spread_ns': delay_spread,
                'doppler_freq_hz': doppler_freq,
                'optimal_modulation': optimal_mod,
                'spectral_efficiency': spectral_eff,
                'throughput_mbps': throughput * (1 + np.random.uniform(-0.1, 0.1)),
                'ber': ber,
                'k_factor': k if channel_type == 'rician' else 0
            })
            
            if (i + 1) % 1000 == 0:
                print(f"  Generated {i + 1}/{self.num_samples} samples...")
        
        df = pd.DataFrame(data)
        return df
    
    def save_dataset(self, filename='data/ml_channel_dataset.csv'):
        """Save generated dataset"""
        df = self.generate_dataset()
        
        # Create data directory if it doesn't exist
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # Save to CSV
        df.to_csv(filename, index=False)
        
        # Also save for time series
        time_series_data = self.generate_time_series(1000)
        time_series_data.to_csv('data/time_series_dataset.csv', index=False)
        
        print(f"\n Datasets saved:")
        print(f"   Main dataset: {filename} ({len(df)} samples)")
        print(f"   Time series: data/time_series_dataset.csv ({len(time_series_data)} samples)")
        
        return df
    
    def generate_time_series(self, length=1000):
        """Generate time series data for sequence models"""
        print(f"\nGenerating time series data ({length} time steps)...")
        
        # Generate correlated time series
        time = np.arange(length)
        
        # Base SNR trend
        base_trend = 20 + 5 * np.sin(2 * np.pi * 0.001 * time)
        
        # Slow fading (shadowing)
        slow_fading = 8 * np.sin(2 * np.pi * 0.01 * time)
        
        # Fast fading (Rayleigh)
        fast_fading_real = np.random.randn(length)
        fast_fading_imag = np.random.randn(length)
        fast_fading = 10 * np.log10(fast_fading_real**2 + fast_fading_imag**2 + 1e-10)
        
        # Total SNR
        snr = base_trend + slow_fading + fast_fading
        snr = np.clip(snr, 0, 35)
        
        # Other parameters
        interference = np.random.exponential(scale=1.5, size=length)
        snr_effective = snr - interference
        
        # Determine modulations
        modulations = []
        for s in snr_effective:
            if s < 4:
                mod = 'BPSK'
            elif s < 10:
                mod = 'QPSK'
            elif s < 16:
                mod = '16QAM'
            elif s < 22:
                mod = '64QAM'
            else:
                mod = '256QAM'
            modulations.append(mod)
        
        # Create DataFrame
        data = {
            'time_step': time,
            'snr_db': snr,
            'snr_effective_db': snr_effective,
            'interference_db': interference,
            'modulation': modulations,
            'fast_fading_db': fast_fading,
            'slow_fading_db': slow_fading
        }
        
        return pd.DataFrame(data)


# Convenience function
def generate_ml_data(num_samples=10000):
    """Generate data for ML training"""
    generator = AdvancedDataGenerator(num_samples=num_samples)
    return generator.save_dataset()