import os
import time
import pandas as pd
from datasets import load_dataset
from codecarbon import EmissionsTracker

def get_file_size_mb(filepath):
    return os.path.getsize(filepath) / (1024 * 1024)

def run_storage_benchmark(num_rows=1000):
    print(f"Loading {num_rows} rows for storage benchmark...")
    
    # 1. Load Data
    dataset = load_dataset("ccdv/pubmed-summarization", split=f"train[:{num_rows}]")
    df = pd.DataFrame(dataset)
    
    # We will use incremental ID for simplicity in this benchmark
    df.insert(0, 'id', [f"P-{str(i).zfill(5)}" for i in range(1, len(df) + 1)])
    article_col = 'article' if 'article' in df.columns else df.columns[1]
    abstract_col = 'abstract' if 'abstract' in df.columns else df.columns[2]
    
    # Clean texts
    print("Cleaning text data...")
    df["article_clean"] = df[article_col].str.replace(r"\s+", " ", regex=True).str.strip()
    df["abstract_clean"] = df[abstract_col].str.replace(r"\s+", " ", regex=True).str.strip()
    df["article_chars"] = df["article_clean"].str.len()
    df["abstract_chars"] = df["abstract_clean"].str.len()
    
    # Create the final Silver DataFrame we want to test storing
    df_silver = df[["id", "article_clean", "abstract_clean", "article_chars", "abstract_chars"]].copy()
    
    os.makedirs("data/silver", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    
    results = []
    
    variants = [
        {"name": "CSV", "ext": ".csv", "write_func": lambda df, path: df.to_csv(path, index=False), "read_func": lambda path: pd.read_csv(path)},
        {"name": "Parquet (Snappy)", "ext": ".snappy.parquet", "write_func": lambda df, path: df.to_parquet(path, index=False, compression='snappy'), "read_func": lambda path: pd.read_parquet(path)},
        {"name": "Parquet (Gzip)", "ext": ".gzip.parquet", "write_func": lambda df, path: df.to_parquet(path, index=False, compression='gzip'), "read_func": lambda path: pd.read_parquet(path)}
    ]
    
    for variant in variants:
        print(f"\n--- Benchmarking {variant['name']} ---")
        filepath = f"data/silver/benchmark_{num_rows}{variant['ext']}"
        
        tracker = EmissionsTracker(project_name=f"storage_{variant['name']}", log_level="error")
        tracker.start()
        
        # Benchmark Write
        start_write = time.time()
        variant["write_func"](df_silver, filepath)
        write_time = time.time() - start_write
        
        # Benchmark Read
        start_read = time.time()
        _ = variant["read_func"](filepath)
        read_time = time.time() - start_read
        
        emissions: float = tracker.stop()
        energy_kwh = tracker._total_energy.kWh
        
        file_size_mb = get_file_size_mb(filepath)
        
        print(f"Write Time: {write_time:.4f}s")
        print(f"Read Time:  {read_time:.4f}s")
        print(f"File Size:  {file_size_mb:.2f} MB")
        print(f"Energy:     {energy_kwh:.6f} kWh")
        print(f"Emissions:  {emissions:.6f} kg CO2eq")
        
        results.append({
            "Variant": variant["name"],
            "Rows": num_rows,
            "Write Time (s)": round(write_time, 4),
            "Read Time (s)": round(read_time, 4),
            "File Size (MB)": round(file_size_mb, 2),
            "Energy (kWh)": round(energy_kwh, 8),
            "CO2eq (kg)": round(emissions, 8)
        })
        
        # Clean up the file to be fair to disk space if needed, or leave them to show teacher
        # We will leave them so you can inspect sizes manually if desired.

    # Save Results to CSV
    results_df = pd.DataFrame(results)
    report_path = "reports/storage_benchmark.csv"
    results_df.to_csv(report_path, index=False)
    
    print(f"\n Benchmark complete! Results saved to {report_path}")
    print("\n" + results_df.to_string(index=False))

if __name__ == "__main__":
    run_storage_benchmark(1000)
