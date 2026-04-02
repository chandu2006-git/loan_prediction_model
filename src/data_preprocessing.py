def preprocess_data(df):
    df.columns = df.columns.str.strip()

    if "loan_id" in df.columns:
        df = df.drop(columns=["loan_id"])

    df = df.fillna(df.median(numeric_only=True))
    df = df.fillna("Unknown")

    return df