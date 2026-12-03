#!/usr/bin/env python3
"""
COMPLETE SYSTEM - Run everything from here
"""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def main():
    print("=" * 70)
    print("    COMPLETE ADAPTIVE MODULATION SYSTEM")
    print("=" * 70)
    
    print("\nSelect an option:")
    print("  1. Quick test (check installation)")
    print("  2. Run main simulation")
    print("  3. Generate synthetic data")
    print("  4. Train ML models")
    print("  5. ML models demo")
    print("  6. Run real-time simulator")
    print("  7. Exit")
    
    choice = input("\nEnter choice (1-7): ").strip()
    
    if choice == '1':
        import quick_test
        print("\n Quick test completed!")
    
    elif choice == '2':
        import main_simulation
        main_simulation.main()
    
    elif choice == '3':
        from data.advanced_generator import generate_ml_data
        try:
            samples = int(input("\nNumber of samples to generate (default=5000): ") or "5000")
            generate_ml_data(samples)
        except:
            generate_ml_data(5000)
    
    elif choice == '4':
        print("\n Training ML models...")
        from ml_training import main as train_ml
        train_ml()
    
    elif choice == '5':
        print("\n Running ML models demo...")
        from ml_demo import main as demo_ml
        demo_ml()
    
    elif choice == '6':
        print("\n⏱  Real-time Simulator - Coming Soon!")
        print("This will include:")
        print("  - Live channel simulation")
        print("  - Real-time modulation adaptation")
        print("  - Dynamic visualization")
    
    elif choice == '7':
        print("\n Goodbye!")
        sys.exit(0)
    
    else:
        print(" Invalid choice. Please run again.")

if __name__ == "__main__":
    main()