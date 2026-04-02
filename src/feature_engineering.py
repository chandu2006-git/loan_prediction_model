def create_features(df):

    df["loan_income_ratio"] = df["loan_amount"] / df["income_annum"]

    df["total_assets"] = (
        df["residential_assets_value"] +
        df["commercial_assets_value"] +
        df["luxury_assets_value"] +
        df["bank_asset_value"]
    )

    return df