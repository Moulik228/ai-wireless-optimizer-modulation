import numpy as np

class AdaptiveModulationController:
    def __init__(self, target_ber=1e-3):
        self.target_ber = target_ber
        self.current_modulation = 'BPSK'
        self.modulation_history = []
        
        # Modulation schemes
        self.schemes = {
            'BPSK': {'threshold': 0, 'rate': 1, 'ber_coeff': 1.0},
            'QPSK': {'threshold': 4, 'rate': 2, 'ber_coeff': 0.5},
            '16QAM': {'threshold': 10, 'rate': 4, 'ber_coeff': 0.75},
            '64QAM': {'threshold': 16, 'rate': 6, 'ber_coeff': 1.0},
            '256QAM': {'threshold': 22, 'rate': 8, 'ber_coeff': 1.5}
        }
    
    def select_modulation(self, snr_db):
        """Select optimal modulation with hysteresis"""
        best_mod = 'BPSK'
        best_rate = 1
        
        # Check all modulations
        for mod, params in self.schemes.items():
            # Add 1 dB hysteresis for switching up
            threshold = params['threshold']
            if params['rate'] > self.schemes[self.current_modulation]['rate']:
                threshold += 1.0
            
            if snr_db >= threshold:
                best_mod = mod
                best_rate = params['rate']
        
        # Switch if different
        if best_mod != self.current_modulation:
            self.current_modulation = best_mod
        
        self.modulation_history.append(best_mod)
        return best_mod, best_rate
    
    def calculate_throughput(self, rate, bandwidth=10e6, efficiency=0.8):
        """Calculate throughput in Mbps"""
        return rate * bandwidth * efficiency / 1e6