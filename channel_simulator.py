import numpy as np

class ChannelSimulator:
    def __init__(self, channel_type='rayleigh'):
        self.channel_type = channel_type
        self.snr = 20.0
        self.time = 0
        
    def update(self, dt=0.1):
        """Update channel state"""
        self.time += dt
        
        if self.channel_type == 'rayleigh':
            # Rayleigh fading
            re = np.random.randn()
            im = np.random.randn()
            fading = np.sqrt(re**2 + im**2)
            self.snr += np.random.uniform(-2, 2) - 10 * np.log10(fading + 1e-10)
        
        elif self.channel_type == 'rician':
            # Rician fading (K-factor = 3)
            k = 3
            los = np.sqrt(k/(k+1))
            scattered = np.sqrt(1/(k+1)) * np.random.randn()
            fading = np.abs(los + scattered)
            self.snr += np.random.uniform(-1, 1) - 5 * np.log10(fading + 1e-10)
        
        else:  # AWGN
            self.snr += np.random.uniform(-0.5, 0.5)
        
        # Keep SNR in reasonable range
        self.snr = max(0, min(35, self.snr))
        
        return self.snr
    
    def get_state(self):
        """Get current channel state"""
        return {
            'time': self.time,
            'snr_db': self.snr,
            'channel_type': self.channel_type
        }