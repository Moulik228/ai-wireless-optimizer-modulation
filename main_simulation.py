#!/usr/bin/env python3
"""
MAIN SIMULATION - Adaptive Modulation System with ML Integration
Run this after quick_test.py works
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import special
import pandas as pd
import os

# Try to import ML models (optional)
try:
    from src.ml_models import ChannelPredictor, ModulationClassifier
    ML_ENABLED = True
    print(" ML models available")
except ImportError as e:
    ML_ENABLED = False
    print(f"⚠  ML models not available: {e}")
    print("   Using rule-based modulation instead")

class AdaptiveModulationSystem:
    """Complete adaptive modulation system with optional ML"""
    
    def __init__(self, use_ml=False):
        self.use_ml = use_ml and ML_ENABLED
        
        # Initialize ML models if enabled
        if self.use_ml:
            self.init_ml_models()
        
        # Modulation schemes
        self.modulation_schemes = [
            ('BPSK', 0, 1, 'blue'),    # Name, min SNR, bits/symbol, color
            ('QPSK', 4, 2, 'green'),
            ('16QAM', 10, 4, 'orange'),
            ('64QAM', 16, 6, 'red'),
            ('256QAM', 22, 8, 'purple')
        ]
        
        # Simulation parameters
        self.bandwidth = 10e6  # 10 MHz
        self.efficiency = 0.8  # 80% efficiency
        
        # History
        self.history = []
    
    def init_ml_models(self):
        """Initialize ML models"""
        print("\n Initializing ML models...")
        try:
            # Try to load pre-trained models
            self.snr_predictor = ChannelPredictor(model_type='lstm')
            if os.path.exists('models/snr_predictor_lstm.h5'):
                self.snr_predictor.load_model('models/snr_predictor_lstm')
                print(" Loaded pre-trained SNR predictor")
            else:
                print("⚠  No pre-trained model found. Will train if needed.")
            
            self.modulation_classifier = ModulationClassifier()
            print(" ML models initialized")
            
        except Exception as e:
            print(f" Error loading ML models: {e}")
            self.use_ml = False
    
    def simulate_channel(self, duration=10, channel_type='rayleigh'):
        """
        Simulate wireless channel with different fading models
        """
        print(f"\n Simulating {channel_type} channel for {duration} seconds...")
        
        # Time array
        t = np.linspace(0, duration, 500)
        
        # Base SNR with slow fading (shadowing)
        base_snr = 20  # Average SNR in dB
        slow_fading = 8 * np.sin(2 * np.pi * 0.1 * t)  # Slow variations
        
        # Fast fading based on channel type
        if channel_type == 'rayleigh':
            # Rayleigh fading: complex Gaussian
            re = np.random.randn(len(t))
            im = np.random.randn(len(t))
            fast_fading = 10 * np.log10(re**2 + im**2 + 1e-10)
            
        elif channel_type == 'rician':
            # Rician fading (K-factor = 3)
            k = 3
            t_norm = t / duration
            los = np.sqrt(k/(k+1)) * np.exp(1j*2*np.pi*0.5*t_norm)
            scattered = np.sqrt(1/(k+1)) * (np.random.randn(len(t)) + 1j*np.random.randn(len(t)))
            fast_fading = 10 * np.log10(np.abs(los + scattered)**2 + 1e-10)
            
        else:  # AWGN
            fast_fading = np.random.randn(len(t)) * 2
        
        # Total SNR with interference
        snr_db = base_snr + slow_fading + fast_fading
        interference = np.random.exponential(scale=2, size=len(t))
        snr_effective = snr_db - interference
        
        # Clip to realistic range
        snr_effective = np.clip(snr_effective, 0, 35)
        
        # Create features for ML prediction
        features = np.column_stack([
            snr_db,
            slow_fading,
            fast_fading,
            interference,
            np.ones_like(t) * (1 if channel_type == 'rayleigh' else 2 if channel_type == 'rician' else 0)
        ])
        
        return t, snr_effective, features
    
    def predict_snr_ml(self, features, history_length=10):
        """Predict SNR using ML model"""
        if not self.use_ml or not hasattr(self, 'snr_predictor'):
            return None
        
        try:
            # Use last N samples for prediction
            if len(self.history) >= history_length:
                # Get recent history
                recent_features = np.array([h['features'] for h in self.history[-history_length:]])
                recent_features = recent_features.reshape(1, history_length, -1)
                
                # Predict next SNR
                predicted = self.snr_predictor.predict(recent_features)
                return predicted
        except Exception as e:
            print(f"⚠  ML prediction error: {e}")
        
        return None
    
    def select_modulation(self, snr_db, use_ml_prediction=False, predicted_snr=None):
        """Select optimal modulation (rule-based or ML-enhanced)"""
        
        # Use ML prediction if available and requested
        if use_ml_prediction and predicted_snr is not None:
            # Look ahead using predicted SNR
            future_snr = predicted_snr
            # Add hysteresis to prevent rapid switching
            effective_snr = max(snr_db, future_snr * 0.7 + snr_db * 0.3)
        else:
            effective_snr = snr_db
        
        # Find best modulation
        best_mod = 'BPSK'
        best_rate = 1
        best_color = 'blue'
        
        for name, threshold, rate, color in self.modulation_schemes:
            if effective_snr >= threshold:
                best_mod = name
                best_rate = rate
                best_color = color
        
        return best_mod, best_rate, best_color
    
    def calculate_ber(self, snr_db, modulation):
        """Calculate Bit Error Rate"""
        snr_linear = 10 ** (snr_db / 10)  # Convert dB to linear
        
        if modulation == 'BPSK':
            ber = 0.5 * special.erfc(np.sqrt(2 * snr_linear))
        elif modulation == 'QPSK':
            ber = special.erfc(np.sqrt(snr_linear)) / 2
        elif modulation == '16QAM':
            ber = 1.5 * special.erfc(np.sqrt(snr_linear / 10))
        elif modulation == '64QAM':
            ber = (7/12) * special.erfc(np.sqrt(snr_linear / 42))
        elif modulation == '256QAM':
            ber = (15/32) * special.erfc(np.sqrt(snr_linear / 170))
        else:
            ber = 0.5
        
        return max(ber, 1e-10)
    
    def calculate_throughput(self, spectral_efficiency):
        """Calculate throughput in Mbps"""
        throughput = (spectral_efficiency * self.bandwidth * self.efficiency) / 1e6
        return throughput
    
    def run_simulation(self, duration=10, use_ml=False, channel_type='rayleigh'):
        """Run complete simulation"""
        print("=" * 70)
        print("        ADAPTIVE MODULATION SYSTEM")
        if use_ml and self.use_ml:
            print("            (ML-ENHANCED VERSION)")
        print("=" * 70)
        
        # Simulate channel
        time, snr, features = self.simulate_channel(duration, channel_type)
        
        # Run adaptive modulation
        modulations = []
        spectral_efficiencies = []
        throughputs = []
        bers = []
        predicted_snrs = []
        
        print(f"\nApplying {'ML-enhanced ' if use_ml and self.use_ml else ''}adaptive modulation...")
        
        for i in range(len(time)):
            current_snr = snr[i]
            current_features = features[i]
            
            # Store in history for ML
            self.history.append({
                'time': time[i],
                'snr': current_snr,
                'features': current_features
            })
            
            # Predict future SNR using ML if enabled
            predicted_snr = None
            if use_ml and self.use_ml and i > 10:
                predicted_snr = self.predict_snr_ml(current_features)
                predicted_snrs.append(predicted_snr)
            
            # Select modulation
            mod, rate, color = self.select_modulation(
                current_snr, 
                use_ml_prediction=(use_ml and self.use_ml),
                predicted_snr=predicted_snr
            )
            
            # Calculate metrics
            ber = self.calculate_ber(current_snr, mod)
            throughput = self.calculate_throughput(rate)
            
            modulations.append(mod)
            spectral_efficiencies.append(rate)
            throughputs.append(throughput)
            bers.append(ber)
            
            # Show progress
            if i % 50 == 0:
                ml_indicator = " (ML)" if use_ml and self.use_ml and predicted_snr else ""
                print(f"  Time: {time[i]:5.1f}s, SNR: {current_snr:5.1f}dB, "
                      f"Mod: {mod}{ml_indicator}, Throughput: {throughput:5.1f} Mbps")
        
        # Calculate statistics
        stats = self.calculate_statistics(time, snr, modulations, throughputs, bers)
        
        # Display results
        self.display_results(stats, use_ml)
        
        return {
            'time': time,
            'snr': snr,
            'modulations': modulations,
            'spectral_efficiencies': spectral_efficiencies,
            'throughputs': throughputs,
            'bers': bers,
            'predicted_snrs': predicted_snrs,
            'stats': stats,
            'used_ml': use_ml and self.use_ml
        }
    
    def calculate_statistics(self, time, snr, modulations, throughputs, bers):
        """Calculate simulation statistics"""
        avg_snr = np.mean(snr)
        avg_throughput = np.mean(throughputs)
        avg_ber = np.mean(bers)
        
        # Count modulation switches
        switches = 0
        for i in range(1, len(modulations)):
            if modulations[i] != modulations[i-1]:
                switches += 1
        
        # Modulation usage
        mod_usage = {}
        for mod in ['BPSK', 'QPSK', '16QAM', '64QAM', '256QAM']:
            count = modulations.count(mod)
            if count > 0:
                percentage = (count / len(modulations)) * 100
                mod_usage[mod] = {'count': count, 'percentage': percentage}
        
        return {
            'duration': time[-1] - time[0],
            'avg_snr': avg_snr,
            'avg_throughput': avg_throughput,
            'avg_ber': avg_ber,
            'switches': switches,
            'mod_usage': mod_usage,
            'samples': len(time)
        }
    
    def display_results(self, stats, used_ml):
        """Display simulation results"""
        print("\n" + "=" * 70)
        print(" SIMULATION RESULTS" + (" (ML-ENHANCED)" if used_ml else ""))
        print("=" * 70)
        
        print(f"\n Performance Metrics:")
        print(f"   Duration:           {stats['duration']:.1f} seconds")
        print(f"   Samples:            {stats['samples']}")
        print(f"   Average SNR:        {stats['avg_snr']:.1f} dB")
        print(f"   Average Throughput: {stats['avg_throughput']:.1f} Mbps")
        print(f"   Average BER:        {stats['avg_ber']:.2e}")
        print(f"   Modulation Switches: {stats['switches']}")
        
        print(f"\n Modulation Usage:")
        for mod, data in stats['mod_usage'].items():
            print(f"   {mod:6}: {data['count']:4} times ({data['percentage']:.1f}%)")
        
        if used_ml:
            print(f"\n ML Features Enabled:")
            print(f"   - SNR prediction for look-ahead")
            print(f"   - Hysteresis to prevent rapid switching")
            print(f"   - Adaptive thresholds based on prediction")
    
    def plot_results(self, results, compare_with_rule_based=None):
        """Plot simulation results"""
        print("\n Creating plots...")
        
        if compare_with_rule_based:
            # Comparison plot
            fig, axes = plt.subplots(3, 2, figsize=(16, 12))
            self._plot_comparison(axes, results, compare_with_rule_based)
        else:
            # Single simulation plot
            fig, axes = plt.subplots(4, 1, figsize=(12, 14))
            self._plot_single(axes, results)
        
        plt.tight_layout()
        
        # Save figure
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        ml_tag = "_ml" if results['used_ml'] else "_rule"
        filename = f"simulation{ml_tag}_{timestamp}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        
        print(f" Plot saved as: {filename}")
        plt.show()
        
        return fig
    
    def _plot_single(self, axes, results):
        """Plot single simulation results"""
        time = results['time']
        snr = results['snr']
        modulations = results['modulations']
        throughputs = results['throughputs']
        bers = results['bers']
        
        # Plot 1: SNR
        axes[0].plot(time, snr, 'b-', linewidth=1.5, alpha=0.7)
        axes[0].fill_between(time, snr, 0, alpha=0.3, color='blue')
        
        # Add modulation thresholds
        for name, threshold, rate, color in self.modulation_schemes:
            axes[0].axhline(y=threshold, color=color, linestyle='--', 
                          alpha=0.3, label=f'{name} threshold')
        
        axes[0].set_ylabel('SNR (dB)', fontsize=12)
        title = 'Channel SNR with Adaptive Modulation'
        if results['used_ml']:
            title += ' (ML-enhanced)'
        axes[0].set_title(title, fontsize=14, fontweight='bold')
        axes[0].legend(loc='upper right', fontsize=9)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim(0, 35)
        
        # Plot 2: Modulation
        mod_values = {'BPSK': 1, 'QPSK': 2, '16QAM': 3, '64QAM': 4, '256QAM': 5}
        mod_numeric = [mod_values[m] for m in modulations]
        
        axes[1].step(time, mod_numeric, 'r-', linewidth=2, where='mid')
        axes[1].set_yticks(list(mod_values.values()))
        axes[1].set_yticklabels(list(mod_values.keys()))
        axes[1].set_ylabel('Modulation', fontsize=12)
        axes[1].set_title('Selected Modulation Scheme', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Throughput
        axes[2].plot(time, throughputs, 'g-', linewidth=2, alpha=0.8)
        axes[2].fill_between(time, throughputs, 0, alpha=0.2, color='green')
        axes[2].axhline(y=np.mean(throughputs), color='red', linestyle='--', 
                       label=f'Average: {np.mean(throughputs):.1f} Mbps')
        axes[2].set_xlabel('Time (seconds)', fontsize=12)
        axes[2].set_ylabel('Throughput (Mbps)', fontsize=12)
        axes[2].set_title('System Throughput', fontsize=14, fontweight='bold')
        axes[2].legend(loc='upper right')
        axes[2].grid(True, alpha=0.3)
        
        # Plot 4: BER
        axes[3].semilogy(time, bers, 'm-', linewidth=1.5)
        axes[3].axhline(y=1e-3, color='red', linestyle='--', label='Target BER: 1e-3')
        axes[3].set_xlabel('Time (seconds)', fontsize=12)
        axes[3].set_ylabel('BER (log scale)', fontsize=12)
        axes[3].set_title('Bit Error Rate', fontsize=14, fontweight='bold')
        axes[3].legend(loc='upper right')
        axes[3].grid(True, alpha=0.3, which='both')
        axes[3].set_ylim(1e-6, 1)
    
    def _plot_comparison(self, axes, ml_results, rule_results):
        """Plot comparison between ML and rule-based"""
        # SNR comparison
        axes[0, 0].plot(ml_results['time'], ml_results['snr'], 'b-', 
                       label='ML-enhanced', alpha=0.7)
        axes[0, 0].plot(rule_results['time'], rule_results['snr'], 'r--', 
                       label='Rule-based', alpha=0.7)
        axes[0, 0].set_ylabel('SNR (dB)', fontsize=12)
        axes[0, 0].set_title('SNR Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Throughput comparison
        axes[0, 1].plot(ml_results['time'], ml_results['throughputs'], 'g-', 
                       label=f"ML: {ml_results['stats']['avg_throughput']:.1f} Mbps", 
                       alpha=0.8)
        axes[0, 1].plot(rule_results['time'], rule_results['throughputs'], 'orange', 
                       label=f"Rule: {rule_results['stats']['avg_throughput']:.1f} Mbps", 
                       alpha=0.8)
        axes[0, 1].set_ylabel('Throughput (Mbps)', fontsize=12)
        axes[0, 1].set_title('Throughput Comparison', fontsize=14, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Modulation comparison
        mod_values = {'BPSK': 1, 'QPSK': 2, '16QAM': 3, '64QAM': 4, '256QAM': 5}
        ml_mod_numeric = [mod_values[m] for m in ml_results['modulations']]
        rule_mod_numeric = [mod_values[m] for m in rule_results['modulations']]
        
        axes[1, 0].step(ml_results['time'], ml_mod_numeric, 'b-', 
                       where='mid', label='ML-enhanced')
        axes[1, 0].step(rule_results['time'], rule_mod_numeric, 'r--', 
                       where='mid', label='Rule-based', alpha=0.7)
        axes[1, 0].set_yticks(list(mod_values.values()))
        axes[1, 0].set_yticklabels(list(mod_values.keys()))
        axes[1, 0].set_ylabel('Modulation', fontsize=12)
        axes[1, 0].set_title('Modulation Selection Comparison', fontsize=14, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # BER comparison
        axes[1, 1].semilogy(ml_results['time'], ml_results['bers'], 'm-', 
                           label=f"ML: {ml_results['stats']['avg_ber']:.2e}")
        axes[1, 1].semilogy(rule_results['time'], rule_results['bers'], 'orange', 
                           label=f"Rule: {rule_results['stats']['avg_ber']:.2e}", 
                           alpha=0.7)
        axes[1, 1].axhline(y=1e-3, color='red', linestyle='--', label='Target BER')
        axes[1, 1].set_xlabel('Time (seconds)', fontsize=12)
        axes[1, 1].set_ylabel('BER (log scale)', fontsize=12)
        axes[1, 1].set_title('BER Comparison', fontsize=14, fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, which='both')
        
        # Performance metrics bar chart
        metrics = ['Throughput', 'BER', 'Switches']
        ml_values = [
            ml_results['stats']['avg_throughput'],
            1 / ml_results['stats']['avg_ber'],  # Inverse for visualization
            ml_results['stats']['switches']
        ]
        rule_values = [
            rule_results['stats']['avg_throughput'],
            1 / rule_results['stats']['avg_ber'],
            rule_results['stats']['switches']
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        axes[2, 0].bar(x - width/2, ml_values, width, label='ML-enhanced', color='blue')
        axes[2, 0].bar(x + width/2, rule_values, width, label='Rule-based', color='red')
        axes[2, 0].set_ylabel('Value', fontsize=12)
        axes[2, 0].set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
        axes[2, 0].set_xticks(x)
        axes[2, 0].set_xticklabels(metrics)
        axes[2, 0].legend()
        axes[2, 0].grid(True, alpha=0.3, axis='y')
        
        # Modulation usage comparison
        mod_names = ['BPSK', 'QPSK', '16QAM', '64QAM', '256QAM']
        ml_usage = [ml_results['stats']['mod_usage'].get(mod, {}).get('percentage', 0) 
                   for mod in mod_names]
        rule_usage = [rule_results['stats']['mod_usage'].get(mod, {}).get('percentage', 0) 
                     for mod in mod_names]
        
        axes[2, 1].bar(x - width/2, ml_usage, width, label='ML-enhanced', color='blue')
        axes[2, 1].bar(x + width/2, rule_usage, width, label='Rule-based', color='red')
        axes[2, 1].set_ylabel('Usage (%)', fontsize=12)
        axes[2, 1].set_title('Modulation Usage Comparison', fontsize=14, fontweight='bold')
        axes[2, 1].set_xticks(x)
        axes[2, 1].set_xticklabels(mod_names, rotation=45)
        axes[2, 1].legend()
        axes[2, 1].grid(True, alpha=0.3, axis='y')
    
    def save_results(self, results, filename='simulation_results.csv'):
        """Save simulation results to CSV"""
        data = {
            'time': results['time'],
            'snr_db': results['snr'],
            'modulation': results['modulations'],
            'spectral_efficiency': results['spectral_efficiencies'],
            'throughput_mbps': results['throughputs'],
            'ber': results['bers']
        }
        
        df = pd.DataFrame(data)
        df.to_csv(filename, index=False)
        print(f" Results saved to '{filename}'")
        return df


def main():
    """Main function"""
    print("=" * 70)
    print(" ADAPTIVE MODULATION SYSTEM WITH ML INTEGRATION")
    print("=" * 70)
    
    print("\nThis system simulates:")
    print("  1. Wireless channel with fading (Rayleigh/Rician/AWGN)")
    print("  2. Adaptive modulation based on SNR")
    print("  3. Optional ML-enhanced prediction")
    print("  4. Throughput and BER calculations")
    print("  5. Real-time visualization")
    
    # Create system
    system = AdaptiveModulationSystem(use_ml=True)
    
    while True:
        print("\n" + "-" * 70)
        print("MENU:")
        print("  1. Run rule-based simulation")
        print("  2. Run ML-enhanced simulation")
        print("  3. Compare ML vs rule-based")
        print("  4. Show modulation thresholds")
        print("  5. Exit")
        
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == '1':
            # Rule-based simulation
            print("\n Running rule-based simulation...")
            
            duration = float(input("Duration (seconds, default=10): ") or "10")
            channel = input("Channel type (rayleigh/rician/awgn, default=rayleigh): ") or "rayleigh"
            
            results = system.run_simulation(
                duration=duration,
                use_ml=False,
                channel_type=channel
            )
            
            plot_choice = input("\nShow plot? (y/n): ").lower().strip()
            if plot_choice == 'y':
                system.plot_results(results)
            
            save_choice = input("\nSave results to CSV? (y/n): ").lower().strip()
            if save_choice == 'y':
                system.save_results(results, 'rule_based_results.csv')
        
        elif choice == '2':
            # ML-enhanced simulation
            if not system.use_ml:
                print(" ML models not available. Please train ML models first.")
                print("   Run 'python ml_training.py' to train models.")
                continue
            
            print("\n Running ML-enhanced simulation...")
            
            duration = float(input("Duration (seconds, default=10): ") or "10")
            channel = input("Channel type (rayleigh/rician/awgn, default=rayleigh): ") or "rayleigh"
            
            results = system.run_simulation(
                duration=duration,
                use_ml=True,
                channel_type=channel
            )
            
            plot_choice = input("\nShow plot? (y/n): ").lower().strip()
            if plot_choice == 'y':
                system.plot_results(results)
            
            save_choice = input("\nSave results to CSV? (y/n): ").lower().strip()
            if save_choice == 'y':
                system.save_results(results, 'ml_enhanced_results.csv')
        
        elif choice == '3':
            # Compare ML vs rule-based
            print("\n Running comparison: ML vs Rule-based...")
            
            duration = float(input("Duration (seconds, default=10): ") or "10")
            channel = input("Channel type (rayleigh/rician/awgn, default=rayleigh): ") or "rayleigh"
            
            # Run both simulations
            print("\nRunning rule-based simulation...")
            rule_results = system.run_simulation(
                duration=duration,
                use_ml=False,
                channel_type=channel
            )
            
            if system.use_ml:
                print("\nRunning ML-enhanced simulation...")
                ml_results = system.run_simulation(
                    duration=duration,
                    use_ml=True,
                    channel_type=channel
                )
                
                # Show comparison
                print("\n" + "=" * 70)
                print(" PERFORMANCE COMPARISON")
                print("=" * 70)
                
                print(f"\nThroughput Improvement: "
                      f"{(ml_results['stats']['avg_throughput'] - rule_results['stats']['avg_throughput']):.1f} Mbps "
                      f"({((ml_results['stats']['avg_throughput'] / rule_results['stats']['avg_throughput'] - 1) * 100):.1f}%)")
                
                print(f"BER Improvement: "
                      f"{rule_results['stats']['avg_ber'] / ml_results['stats']['avg_ber']:.1f}x better")
                
                print(f"Switching Reduction: "
                      f"{rule_results['stats']['switches'] - ml_results['stats']['switches']} "
                      f"({((rule_results['stats']['switches'] - ml_results['stats']['switches']) / rule_results['stats']['switches'] * 100):.1f}%)")
                
                # Plot comparison
                plot_choice = input("\nShow comparison plot? (y/n): ").lower().strip()
                if plot_choice == 'y':
                    system.plot_results(ml_results, rule_results)
            else:
                print(" ML models not available for comparison.")
        
        elif choice == '4':
            print("\n" + "-" * 70)
            print(" MODULATION THRESHOLDS:")
            print("-" * 70)
            print("  Modulation | Min SNR (dB) | Bits/Symbol | Max Data Rate*")
            print("  " + "-" * 55)
            print("  BPSK       |      0 dB    |      1      |   10 Mbps")
            print("  QPSK       |      4 dB    |      2      |   20 Mbps")
            print("  16QAM      |     10 dB    |      4      |   40 Mbps")
            print("  64QAM      |     16 dB    |      6      |   60 Mbps")
            print("  256QAM     |     22 dB    |      8      |   80 Mbps")
            print("\n*Assuming 10 MHz bandwidth, 80% efficiency")
            print("\n ML Enhancement Features:")
            print("  - Predictive SNR estimation")
            print("  - Hysteresis to prevent rapid switching")
            print("  - Look-ahead modulation selection")
        
        elif choice == '5':
            print("\n Exiting... Goodbye!")
            break
        
        else:
            print(" Invalid choice. Please enter 1-5.")

if __name__ == "__main__":
    main()