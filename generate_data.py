import numpy as np
import pandas as pd

def generate_channel_data(num_samples=1000):
    """Generate synthetic channel data"""
    print(f"Generating {num_samples} channel samples...")
    
    data = []
    for i in range(num_samples):
        # Random channel parameters
        snr = np.random.uniform(0, 30)
        fading = np.random.exponential(scale=2)
        interference = np.random.exponential(scale=1)
        
        # Adaptive modulation based on SNR
        if snr < 4:
            modulation = 'BPSK'
            rate = 1.0
        elif snr < 10:
            modulation = 'QPSK'
            rate = 2.0
        elif snr < 16:
            modulation = '16QAM'
            rate = 4.0
        elif snr < 22:
            modulation = '64QAM'
            rate = 6.0
        else:
            modulation = '256QAM'
            rate = 8.0
        
        # Calculate throughput (simplified)
        throughput = rate * 10 * (1 + np.random.uniform(-0.1, 0.1))
        
        data.append({
            'sample_id': i,
            'snr_db': snr,
            'fading_db': 20 * np.log10(fading + 1e-10),
            'interference_db': interference,
            'modulation': modulation,
            'throughput_mbps': throughput
        })
    
    df = pd.DataFrame(data)
    df.to_csv('data/channel_dataset.csv', index=False)
    print(f" Data saved to 'data/channel_dataset.csv'")
    print(f"   Samples: {len(df)}")
    print(f"   Columns: {list(df.columns)}")
    
    return df

if __name__ == "__main__":
    generate_channel_data(5000)