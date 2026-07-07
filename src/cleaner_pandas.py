# src/cleaner_pandas.py

import pandas as pd
import numpy as np
from pathlib import Path

def load_data(file_path):
    df = pd.read_csv(file_path, sep=';', decimal='.')
    return df

def remove_duplicates(df):
    initial = len(df)
    df = df.drop_duplicates()
    print(f"Удалено дубликатов: {initial - len(df)}")
    return df

def handle_outliers_iqr(df, columns, multiplier=1.5):
    """Удаление выбросов по IQR."""
    initial = len(df)
    mask = pd.Series(True, index=df.index)
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - multiplier * IQR
        upper = Q3 + multiplier * IQR
        mask &= (df[col] >= lower) & (df[col] <= upper)
    df = df[mask]
    print(f"Удалено строк с выбросами: {initial - len(df)}")
    return df

def clean_data(df):
    # удаление дубликатов
    df = remove_duplicates(df)
    
    # удаление выбросов
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'quality' in numeric_cols:
        numeric_cols.remove('quality')
    df = handle_outliers_iqr(df, numeric_cols)
    
    # проверка пропусков
    if df.isnull().sum().sum() > 0:
        print("Обнаружены пропуски, заполняем медианой")
        df = df.fillna(df.median())
    
    return df

def save_clean_data(df, output_path):
    df.to_csv(output_path, index=False)
    print(f"Очищенные данные сохранены в {output_path}")

if __name__ == "__main__":
    # Пути
    base_dir = Path(__file__).parent.parent
    raw_path = base_dir / "data" / "raw" / "winequality-red.csv"
    processed_path = base_dir / "data" / "processed" / "wine_clean.csv"
    
    if not raw_path.exists():
        print(f"Файл не найден: {raw_path}")
        exit(1)
    
    # на случай, если processed/ не создана
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    
    df_raw = load_data(raw_path)
    print(f"Исходное количество строк: {len(df_raw)}")
    
    df_clean = clean_data(df_raw)
    print(f"Количество строк после очистки: {len(df_clean)}")
    
    save_clean_data(df_clean, processed_path)