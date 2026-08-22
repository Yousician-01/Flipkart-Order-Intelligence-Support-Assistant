from pathlib import Path

import pandas as pd 


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "orders_dataset.csv"

def main():
    df = pd.read_csv(DATA_PATH)

    print("PART 1 - DATASET VERIFICATION")

    # Basic Structure

    print("\n1. DATASET SHAPE")
    print("-" * 50)
    print(f"Rows:   {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print("\nColumns:")
    for column in df.columns:
        print(f"  • {column}")

    # Data types

    print("\n2. DATA TYPES")
    print("-" * 70)
    print(df.dtypes)

    # Missing values

    print("\n3. MISSING VALUES")
    print("-" * 70)

    missing = (df.isna().sum().to_frame("missing_count"))
    missing["missing_pct"] = (missing["missing_count"] / len(df)*100)

    print(missing[missing["missing_count"] > 0])

    # Target distribution

    print("\n4. TARGET DISTRIBUTION")
    print("-" * 70)

    return_counts = df["returned"].value_counts().sort_index()
    return_rates = df["returned"].value_counts(normalize=True).sort_index()

    for value in return_counts.index:
        label = "Not Returned" if value==0 else "Returned"

        print(
            f"{label:15s}: "
            f"{return_counts[value]:4d} "
            f"({return_rates[value] * 100:.2f}%)"
        )

    print(
        f"\nOverall return rate: "
        f"{df['returned'].mean() * 100:.2f}%"
    )

    # Return rate by product category

    print("\n5. RETURN RATE BY PRODUCT CATEGORY")
    print("-" * 70)

    category_analysis = (
        df.groupby("product_category")["returned"]
        .agg(
            orders="count",
            returned="sum",
            return_rate="mean",
            
        )
    )

    category_analysis["return_rate"] *= 100

    print(category_analysis.round(2))

    # Return rate by payment method

    print("\n6. RETURN RATE BY PAYMENT METHOD")
    print("-" * 70)

    payment_analysis = (
        df.groupby("payment_method")["returned"]
        .agg(
            orders="count",
            returned="sum",
            return_rate="mean",
        )
    )

    payment_analysis["return_rate"] *= 100

    print(payment_analysis.round(2))

    # Rating missingness by payment method

    print("\n7. RATING MISSINGNESS BY PAYMENT METHOD")
    print("-" * 70)

    missingness = (
        df.groupby("payment_method")["rating_given"]
        .apply(lambda x: x.isna().mean() * 100)
        .rename("missing_rate")
    )

    print(missingness.round(2))

    cod_missing = missingness.get("COD", 0)

    non_cod = df[df["payment_method"] != "COD"]

    non_cod_missing = (non_cod["rating_given"].isna().mean()*100)

    print(f"\nCOD missing rate:     {cod_missing:.2f}%")
    print(f"Non-COD missing rate:   {non_cod_missing:.2f}%")
    print(f"Gap:                    {cod_missing - non_cod_missing:.2f} percentage points")

if __name__ == "__main__":
    main()