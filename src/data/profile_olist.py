
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")

def main():
    csv_files = sorted(RAW_DIR.glob("*.csv"))

    print("=" * 65)
    print("NEXUS 2.0 - OLIST DATA INVENTORY")
    print("=" * 65)

    if not csv_files:
        print("ERROR: No CSV files found.")
        return

    print(f"\nTotal CSV files found: {len(csv_files)}")

    for file in csv_files:
        print(f"\n{'-' * 55}")
        print(f"File: {file.name}")
        print(f"Size: {file.stat().st_size / (1024 * 1024):.2f} MB")

        try:
            df = pd.read_csv(file, nrows=5)
            print(f"Columns: {len(df.columns)}")
            print("Column names:", df.columns.tolist())
            print("\nSample:")
            print(df.head(2).to_string(index=False))
        except Exception as error:
            print(f"READ ERROR: {error}")

    print("\n" + "=" * 65)
    print("INVENTORY COMPLETE")
    print("=" * 65)

if __name__ == "__main__":
    main()
