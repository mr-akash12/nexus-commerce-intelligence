
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")


def main():
    csv_files = sorted(RAW_DIR.glob("*.csv"))

    print("=" * 70)
    print("NEXUS 2.0 - DATA QUALITY AUDIT")
    print("=" * 70)

    if not csv_files:
        print("ERROR: No CSV files found.")
        return

    for file in csv_files:
        print(f"\n{'-' * 70}")
        print(f"FILE: {file.name}")

        try:
            df = pd.read_csv(file)

            print(f"Total Rows: {len(df):,}")
            print(f"Total Columns: {len(df.columns)}")
            print(f"Duplicate Rows: {df.duplicated().sum():,}")

            print("\nDATA TYPES:")
            print(df.dtypes.to_string())

            print("\nMISSING VALUES:")
            missing = df.isnull().sum()
            missing = missing[missing > 0]

            if missing.empty:
                print("No missing values found.")
            else:
                print(missing.to_string())

            print("\nUNIQUE VALUES:")
            print(df.nunique().to_string())

        except Exception as error:
            print(f"AUDIT ERROR: {error}")

    print("\n" + "=" * 70)
    print("DATA QUALITY AUDIT COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
