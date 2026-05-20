"""
PersonaSense v1
Text Preprocessing Pipeline for Big Five Personality Prediction

Input  : data/essays.csv
Output : data/essays_preprocessed.csv
"""

import pandas as pd
import re
import sys



# 1. Load Dataset

def load_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="latin1")
        print(f"[INFO] Dataset loaded successfully from {path}")
        print(f"[INFO] Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        sys.exit(1)



# 2. Select & Rename Columns

def select_and_rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = ['TEXT', 'cEXT', 'cNEU', 'cAGR', 'cCON', 'cOPN']

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        print(f"[ERROR] Missing columns: {missing}")
        sys.exit(1)

    df = df[required_cols]
    df.columns = ['text', 'EXT', 'NEU', 'AGR', 'CON', 'OPN']

    print("[INFO] Columns selected and renamed")
    return df



# 3. Encode Labels (y/n -> 1/0)

def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    label_map = {'y': 1, 'n': 0}
    label_cols = ['EXT', 'NEU', 'AGR', 'CON', 'OPN']

    for col in label_cols:
        df[col] = df[col].map(label_map)

        if df[col].isnull().any():
            print(f"[ERROR] Invalid label values found in column {col}")
            sys.exit(1)

    print("[INFO] Labels encoded successfully (y/n → 1/0)")
    return df



# 4. Text Cleaning Function (Psychology-Safe)

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+", "", text)        # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)       # keep letters only
    text = re.sub(r"\s+", " ", text).strip()  # normalize spaces

    return text



# 5. Apply Text Cleaning

def apply_text_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    df['clean_text'] = df['text'].apply(clean_text)

    before = len(df)
    df = df[df['clean_text'].str.len() > 0]
    after = len(df)

    print(f"[INFO] Text cleaned. Removed {before - after} empty rows.")
    return df



# 6. Class Balance Report

def print_class_distribution(df: pd.DataFrame):
    print("\n[INFO] Class distribution per trait:")
    for col in ['EXT', 'NEU', 'AGR', 'CON', 'OPN']:
        dist = df[col].value_counts(normalize=True)
        print(f"\n{col}")
        print(dist)



# 7. Save Preprocessed Dataset

def save_data(df: pd.DataFrame, output_path: str):
    df.to_csv(output_path, index=False)
    print(f"\n[INFO] Preprocessed dataset saved to {output_path}")



# 8. Main Pipeline

def main():
    input_path = "data/essays.csv"
    output_path = "data/essays_preprocessed.csv"

    df = load_data(input_path)
    df = select_and_rename_columns(df)
    df = encode_labels(df)
    df = apply_text_cleaning(df)

    print_class_distribution(df)
    save_data(df, output_path)

    print("\n[SUCCESS] Preprocessing completed successfully.")


if __name__ == "__main__":
    main()
