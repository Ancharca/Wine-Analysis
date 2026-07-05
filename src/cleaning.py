from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pathlib import Path

def init_spark(app_name="WineCleaner"):
    """Создаёт SparkSession в локальном режиме."""
    return SparkSession.builder \
        .appName(app_name) \
        .master("local[*]") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .getOrCreate()

def load_data(spark, file_path):
    df = spark.read \
        .option("header", "true") \
        .option("sep", ";") \
        .option("decimal", ".") \
        .option("inferSchema", "true") \
        .csv(str(file_path))
    return df

def remove_duplicates(df):
    """Удаление полных дубликатов."""
    initial_count = df.count()
    df = df.dropDuplicates()
    print(f"Удалено дубликатов: {initial_count - df.count()}")
    return df


def clean_data(df):
    """Основная функция очистки."""
    df = remove_duplicates(df)
    
    # Числовые колонки (кроме quality)
    numeric_cols = [f.name for f in df.schema.fields if f.name != 'quality']
    df = handle_outliers_iqr(df, numeric_cols)
    
    # Заполнение пропусков (если есть)
    for col_name in df.columns:
        null_count = df.filter(col(col_name).isNull()).count()
        if null_count > 0:
            median = df.approxQuantile(col_name, [0.5], 0.0)[0]
            df = df.fillna({col_name: median})
            print(f"Колонка {col_name} заполнена медианой {median}")
    
    return df

def save_clean_data(df, output_path):
    """Сохранение очищенных данных."""
    df.coalesce(1).write \
        .mode("overwrite") \
        .option("header", "true") \
        .option("sep", ",") \
        .csv(str(output_path))

if __name__ == "__main__":
    # Пути
    base_dir = Path(__file__).parent.parent
    raw_path = base_dir / "data" / "raw" / "winequality-red.csv"
    processed_dir = base_dir / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    temp_output = processed_dir / "temp_clean"
    
    spark = init_spark()
    
    df_raw = load_data(spark, raw_path)
    print(f"Исходное количество строк: {df_raw.count()}")
    
    df_clean = clean_data(df_raw)
    print(f"Количество строк после очистки: {df_clean.count()}")
    
    save_clean_data(df_clean, temp_output)
    
    # Перемещение файла
    import shutil
    import glob
    csv_files = glob.glob(str(temp_output / "*.csv"))
    if csv_files:
        shutil.move(csv_files[0], processed_dir / "wine_clean.csv")
        shutil.rmtree(temp_output)
        print(f"✅ Очищенные данные сохранены в {processed_dir / 'wine_clean.csv'}")
    
    spark.stop()