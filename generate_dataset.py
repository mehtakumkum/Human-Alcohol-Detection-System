"""
generate_dataset.py — Standalone script to generate synthetic training data.

Run this script to create the dataset.csv file used for model training.
The generated data simulates realistic feature distributions for both
sober and drunk behaviors.

Usage:
    python generate_dataset.py
    python generate_dataset.py --samples 5000
"""

import argparse
from model import generate_synthetic_dataset, DATASET_PATH


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic drunk/sober dataset for training."
    )
    parser.add_argument(
        "--samples", type=int, default=2000,
        help="Total number of samples to generate (default: 2000)"
    )
    parser.add_argument(
        "--output", type=str, default=DATASET_PATH,
        help=f"Output CSV file path (default: {DATASET_PATH})"
    )
    args = parser.parse_args()
    
    print("=" * 60)
    print("  Generating Synthetic Drunk Detection Dataset")
    print("=" * 60)
    
    df = generate_synthetic_dataset(
        n_samples=args.samples,
        save_path=args.output,
    )
    
    # Show some statistics
    print(f"\nDataset Summary:")
    print(df.describe().round(3).to_string())
    
    print(f"\n[OK] Done! Dataset saved to: {args.output}")
    print(f"   Next step: Train the model with 'python model.py'")


if __name__ == "__main__":
    main()
