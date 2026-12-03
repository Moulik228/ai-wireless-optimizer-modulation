#!/usr/bin/env python3
"""
QUICK TEST - Run this first to check everything works
"""

print("=" * 60)
print("    CHANNEL ADAPTIVE MODULATION - QUICK TEST")
print("=" * 60)

# Test imports
try:
    import numpy as np
    print(" NumPy installed successfully")
    print(f"   Version: {np.__version__}")
except:
    print(" NumPy not installed")

try:
    import matplotlib.pyplot as plt
    print(" Matplotlib installed successfully")
except:
    print(" Matplotlib not installed")

try:
    from scipy import special
    print(" SciPy installed successfully")
except:
    print(" SciPy not installed")

# Simple simulation test
print("\n" + "-" * 60)
print("Running simple channel simulation...")

# Create time array
time = np.linspace(0, 10, 100)

# Simulate SNR with fading
snr = 20 + 5 * np.sin(2 * np.pi * 0.5 * time) + 3 * np.random.randn(100)

# Simple adaptive modulation
modulation_schemes = {
    'BPSK': 0,
    'QPSK': 4,
    '16QAM': 10,
    '64QAM': 16,
    '256QAM': 22
}

print("\nAdaptive Modulation Example:")
print("-" * 30)
for i, s in enumerate(snr[::20]):  # Check every 20th sample
    selected = 'BPSK'
    for mod, threshold in modulation_schemes.items():
        if s >= threshold:
            selected = mod
    print(f"  SNR: {s:5.1f} dB → Modulation: {selected}")

print("\n" + "=" * 60)
print(" TEST COMPLETE!")
print("=" * 60)

# Ask user what to do next
print("\nNext steps:")
print("1. Install packages: pip install -r requirements.txt")
print("2. Run main simulation: python main_simulation.py")