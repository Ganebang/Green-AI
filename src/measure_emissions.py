import os
import platform
import pandas as pd
import hashlib
from datasets import load_dataset
from codecarbon import EmissionsTracker
from schemas import BronzeSchema, SilverSchema
from pydantic import ValidationError

def generate_article_id(text):
    """Helper function to generate a unique hash for the article text."""
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()[:12]

def measure_pipeline_emissions(num_rows=100):
    print(f"Hardware Context: {platform.system()} {platform.release()} - {platform.machine()}")
    print(f"Sample Size: {num_rows} rows")
    
    # Initialize CodeCarbon Tracker
    tracker = EmissionsTracker(
        project_name="pubmed_silver_ingestion",
        output_dir="reports",
        measure_power_secs=1, # Measure frequently for short operations
    )
    
    tracker.start()
    
    # Simulated database of already processed IDs to test idempotence
    processed_ids_db = set()
    valid_silver_records = []
    
    try:
        print("Loading raw dataset (simulating newly arriving files)...")
        dataset = load_dataset("ccdv/pubmed-summarization", split=f"train[:{num_rows}]")
        
        # Determine columns
        df_raw = pd.DataFrame(dataset)
        article_col = 'article' if 'article' in df_raw.columns else df_raw.columns[0]
        abstract_col = 'abstract' if 'abstract' in df_raw.columns else df_raw.columns[1]
        
        print("Starting Data Engineering Workflow...")
        
        # We'll use a simple counter for incremental IDs
        incremental_counter = 1
        
        # Iterate through incoming rows to demonstrate the pipeline logic row-by-row
        for idx, row in df_raw.iterrows():
            raw_text = str(row[article_col])
            raw_abstract = str(row[abstract_col])
            
            # ==========================================
            # WORKFLOW STEP 1: Enforcing Idempotence
            # ==========================================
            # To avoid duplicate appends, we hash the text to see if we've processed it before.
            content_hash = generate_article_id(raw_text)
            if content_hash in processed_ids_db:
                continue
            
            # ==========================================
            # WORKFLOW STEP 2: ID Generation (Incremental)
            # ==========================================
            # Since the user requested incremental IDs, we assign the next available number.
            article_id = f"P-{str(incremental_counter).zfill(5)}"
            incremental_counter += 1
            
            # ==========================================
            # WORKFLOW STEP 3: Schema Validation (Bronze)
            # ==========================================
            # Validate the incoming data against our data contract.
            # If it fails (e.g. empty text), it raises a ValidationError and is skipped/quarantined.
            try:
                bronze_record = BronzeSchema(
                    id=article_id,
                    article=raw_text,
                    abstract=raw_abstract,
                    source_split="train"
                )
            except ValidationError as e:
                # print(f"Validation failed for row {idx}, quarantining record.")
                continue
            
            # Mark as processed in our idempotent database using the hash!
            processed_ids_db.add(content_hash)
            
            # ==========================================
            # WORKFLOW STEP 4: Promotion to Silver
            # ==========================================
            # Perform necessary transformations (cleaning and lengths) and prepare for Parquet save.
            clean_article = bronze_record.article.strip()
            clean_abstract = bronze_record.abstract.strip()
            
            article_chars = len(clean_article)
            abstract_chars = len(clean_abstract)
            # Rough approximation of tokens (words)
            approx_tokens = len(clean_article.split())
            
            # Validate against Silver Schema before appending
            try:
                silver_record = SilverSchema(
                    id=bronze_record.id,
                    article_clean=clean_article,
                    abstract_clean=clean_abstract,
                    article_chars=article_chars,
                    abstract_chars=abstract_chars,
                    approx_tokens=approx_tokens
                )
                valid_silver_records.append(silver_record.dict())
            except ValidationError:
                continue

        # Convert validated Silver records back to a dataframe
        df_silver = pd.DataFrame(valid_silver_records)
        
        # Final step of Promotion to Silver: Save to efficient Parquet format
        silver_path = os.path.join("data", "silver", "sample.parquet")
        print(f"Saving {len(df_silver)} valid records to Parquet at {silver_path}...")
        
        os.makedirs(os.path.dirname(silver_path), exist_ok=True)
        df_silver.to_parquet(silver_path, index=False)
        print("Data saved successfully.")
        
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # Stop tracker and gather metrics
        emissions: float = tracker.stop()
        
        print("\n--- Emissions Report ---")
        print(f"Duration: {tracker._total_energy.time} seconds")
        print(f"Energy Consumed: {tracker._total_energy.kWh:.6f} kWh")
        print(f"Emissions: {emissions:.6f} kg CO2eq")
        print("-------------------------\n")

if __name__ == "__main__":
    measure_pipeline_emissions(100)
