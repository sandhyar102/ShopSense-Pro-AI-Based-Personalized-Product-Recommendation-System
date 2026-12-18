
import os
import re
import glob
import pandas as pd
import numpy as np


# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets")
OUTPUT_FILE = os.path.join(BASE_DIR, "cleaned_products.csv")


# ============================================================
# 2. STANDARDIZED COLUMN ALIASES
# ============================================================

ALIASES = {
    "product_id": [
        "product_id", "product id", "id", "asin"
    ],
    "product_name": [
        "product_name", "product name", "name", "title"
    ],
    "category": [
        "category", "product_category", "product category"
    ],
    "actual_price": [
        "actual_price", "actual price",
        "original_price", "original price",
        "list_price"
    ],
    "discounted_price": [
        "discounted_price", "discounted price",
        "discount_price", "discount price", "price"
    ],
    "discount_percentage": [
        "discount_percentage", "discount percentage",
        "discount", "discount_percent"
    ],
    "rating": [
        "rating", "stars", "product_rating"
    ],
    "rating_count": [
        "rating_count", "rating count",
        "reviews", "review_count", "review count"
    ],
    "about_product": [
        "about_product", "about product",
        "description", "product_description",
        "product description"
    ],
    "img_link": [
        "img_link", "img link", "image_url",
        "image url", "image", "image_link"
    ],
    "product_link": [
        "product_link", "product link",
        "url", "product_url"
    ]
}


# ============================================================
# 3. NORMALIZE COLUMN NAMES
# ============================================================

def normalize_column(name):
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).strip().lower()
    ).strip("_")


def find_column(columns, possible_names):
    normalized = {
        normalize_column(col): col
        for col in columns
    }

    for name in possible_names:
        key = normalize_column(name)

        if key in normalized:
            return normalized[key]

    return None


# ============================================================
# 4. EXTRACT NUMERIC VALUES
# ============================================================

def extract_numeric_scalar(value):
    """
    Converts prices, ratings, discounts and review counts
    into numeric values.

    Examples:
    ₹1,299.00 -> 1299.00
    4.2 out of 5 -> 4.2
    50% -> 50
    Missing or invalid values -> NaN
    """

    if pd.isna(value):
        return np.nan

    cleaned_str = str(value).strip()

    if not cleaned_str:
        return np.nan

    # Remove currency separators and symbols.
    cleaned_str = cleaned_str.replace(",", "")
    cleaned_str = cleaned_str.replace("₹", "")
    cleaned_str = cleaned_str.replace("$", "")
    cleaned_str = cleaned_str.replace("€", "")
    cleaned_str = cleaned_str.replace("£", "")
    cleaned_str = cleaned_str.strip()

    # Handle ratings such as "4.2 out of 5".
    if "out of" in cleaned_str.lower():
        cleaned_str = cleaned_str.lower().split(
            "out of"
        )[0].strip()

    # Extract the first numeric value.
    match = re.search(
        r"[-+]?(?:\d+\.?\d*|\.\d+)",
        cleaned_str
    )

    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return np.nan

    return np.nan


# ============================================================
# 5. DETECT PRODUCT CATEGORY
# ============================================================

def clean_category(filename):
    name = os.path.basename(filename).lower()

    if "air conditioner" in name:
        return "Air Conditioners"

    if "electronics" in name:
        return "All Electronics"

    if "amazon fashion" in name:
        return "Amazon Fashion"

    if "baby" in name:
        return "Baby Fashion"

    if "beauty" in name or "grooming" in name:
        return "Beauty & Grooming"

    if "ethnic" in name:
        return "Ethnic Wear"

    if "clothing" in name:
        return "Clothing"

    return "Other"


# ============================================================
# 6. LOAD AND STANDARDIZE EACH CSV
# ============================================================

def load_and_standardize(filepath):

    try:
        df = pd.read_csv(
            filepath,
            encoding="utf-8-sig"
        )

    except UnicodeDecodeError:
        df = pd.read_csv(
            filepath,
            encoding="latin1"
        )

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    output = pd.DataFrame(index=df.index)

    for standard_name, aliases in ALIASES.items():

        original_column = find_column(
            df.columns,
            aliases
        )

        if original_column is not None:
            output[standard_name] = df[
                original_column
            ]

        else:
            output[standard_name] = np.nan

    # Assign category using the source filename.
    output["category"] = clean_category(filepath)

    output["source_file"] = os.path.basename(
        filepath
    )

    return output


# ============================================================
# 7. MAIN DATA-CLEANING PIPELINE
# ============================================================

def main():

    print("=" * 60)
    print("SHOPSENSE PRO - DATA CLEANING PIPELINE")
    print("=" * 60)

    # Verify the datasets folder.
    if not os.path.isdir(DATA_DIR):
        print(
            "\nERROR: Create a 'datasets' folder "
            "beside this script."
        )
        return

    # Find all CSV files.
    files = glob.glob(
        os.path.join(DATA_DIR, "*.csv")
    )

    if not files:
        print(
            "\nERROR: No CSV files found inside "
            "the datasets folder."
        )
        return

    frames = []

    # Read and standardize all datasets.
    for filepath in files:

        print(
            "\nProcessing:",
            os.path.basename(filepath)
        )

        try:
            part = load_and_standardize(filepath)

            frames.append(part)

            print(
                "Rows loaded:",
                len(part)
            )

        except Exception as error:
            print(
                "Extraction error:",
                os.path.basename(filepath),
                error
            )

    if not frames:
        print(
            "\nERROR: No datasets could be processed."
        )
        return

    # Combine all product datasets.
    products = pd.concat(
        frames,
        ignore_index=True
    )

    initial_count = len(products)

    print("\nTotal rows combined:", initial_count)

    # ========================================================
    # 8. CLEAN TEXT COLUMNS
    # ========================================================

    text_columns = [
        "product_name",
        "category",
        "about_product",
        "product_link",
        "img_link",
        "product_id"
    ]

    for col in text_columns:

        products[col] = (
            products[col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        # Replace text placeholders for missing values.
        products[col] = products[col].replace(
            {"nan": "", "None": "", "none": ""}
        )

    # Remove rows without product names.
    products = products[
        products["product_name"].str.strip().ne("")
    ].copy()

    print(
        "Rows after removing missing product names:",
        len(products)
    )

    # ========================================================
    # 9. CONVERT NUMERIC COLUMNS
    # ========================================================

    numeric_columns = [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count"
    ]

    for col in numeric_columns:

        products[col] = products[col].apply(
            extract_numeric_scalar
        )

    # ========================================================
    # 10. VALIDATE PRICES - FIX FOR ₹0 PRODUCTS
    # ========================================================

    # Treat zero and negative prices as invalid.
    products["actual_price"] = (
        products["actual_price"].where(
            products["actual_price"] > 0,
            np.nan
        )
    )

    products["discounted_price"] = (
        products["discounted_price"].where(
            products["discounted_price"] > 0,
            np.nan
        )
    )

    # Use discounted price when valid.
    # Otherwise, fall back to actual price.
    products["display_price"] = (
        products["discounted_price"].fillna(
            products["actual_price"]
        )
    )

    # Remove products without a valid price.
    missing_price_count = int(
        products["display_price"].isna().sum()
    )

    zero_price_count = int(
        (products["display_price"] <= 0).sum()
    )

    products = products[
        products["display_price"].notna()
        & (products["display_price"] > 0)
    ].copy()

    print(
        "Products removed due to missing prices:",
        missing_price_count
    )

    print(
        "Products removed due to zero or invalid prices:",
        zero_price_count
    )

    print(
        "Rows remaining with valid prices:",
        len(products)
    )

    # ========================================================
    # 11. CLEAN RATINGS, DISCOUNTS AND REVIEW COUNTS
    # ========================================================

    # Missing ratings are imputed with 3.8.
    products["rating"] = (
        products["rating"]
        .fillna(3.8)
        .clip(lower=1.0, upper=5.0)
    )

    # Invalid negative review counts are replaced with zero.
    products["rating_count"] = (
        products["rating_count"]
        .where(products["rating_count"] >= 0, np.nan)
        .fillna(0)
    )

    # Keep discounts within a valid percentage range.
    products["discount_percentage"] = (
        products["discount_percentage"]
        .where(
            products["discount_percentage"].between(0, 100),
            np.nan
        )
        .fillna(0)
    )

    # ========================================================
    # 12. REMOVE DUPLICATE PRODUCTS
    # ========================================================

    before_duplicates = len(products)

    products = products.drop_duplicates(
        subset=[
            "product_name",
            "category",
            "display_price"
        ]
    ).copy()

    duplicates_removed = (
        before_duplicates - len(products)
    )

    print(
        "Duplicate products removed:",
        duplicates_removed
    )

    # ========================================================
    # 13. FINAL VALIDATION
    # ========================================================

    # Ensure all remaining prices are positive.
    products = products[
        products["display_price"].notna()
        & (products["display_price"] > 0)
    ].copy()

    # Round numeric display values for consistency.
    products["display_price"] = (
        products["display_price"].round(2)
    )

    products["actual_price"] = (
        products["actual_price"].round(2)
    )

    products["discounted_price"] = (
        products["discounted_price"].round(2)
    )

    products["rating"] = (
        products["rating"].round(1)
    )

    # ========================================================
    # 14. SAVE CLEANED DATASET
    # ========================================================

    products.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("DATA CLEANING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nOutput file:")
    print(OUTPUT_FILE)

    print("\nOriginal combined rows:", initial_count)
    print("Final cleaned products:", len(products))

    print("\nProducts by category:")
    print(products["category"].value_counts())

    print("\nPrice summary:")
    print(products["display_price"].describe())

    print(
        "\nZero-priced products remaining:",
        int((products["display_price"] <= 0).sum())
    )

    print(
        "\nMissing prices remaining:",
        int(products["display_price"].isna().sum())
    )

    print("\nYou can now run ShopSense Pro.")


# ============================================================
# 15. RUN THE PIPELINE
# ============================================================

if __name__ == "__main__":
    main()
