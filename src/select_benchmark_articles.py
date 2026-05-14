import os
import pandas as pd
from datasets import load_dataset
import hashlib
def select_articles(num_rows=500):
    print(f"Loading {num_rows} rows from dataset for benchmark selection...")
    dataset = load_dataset("ccdv/pubmed-summarization", split=f"train[:{num_rows}]")
    
    df = pd.DataFrame(dataset)
    # Insert an incremental 'id' column
    df.insert(0, 'id', [f"P-{str(i).zfill(5)}" for i in range(1, len(df) + 1)])
    
    article_col = 'article' if 'article' in df.columns else df.columns[1]
    abstract_col = 'abstract' if 'abstract' in df.columns else df.columns[2]
    
    # Calculate lengths
    df['length'] = df[article_col].apply(lambda x: len(str(x).split()))
    df['abstract_length'] = df[abstract_col].apply(lambda x: len(str(x).split()))
    
    # Filter out noisy rows where the abstract is as long or longer than the article
    valid_df = df[(df['length'] >= 50) & (df['length'] > df['abstract_length'] * 2)].copy()
    
    # Categorize by length (Adjusted for PubMed's naturally long articles)
    short_df = valid_df[valid_df['length'] < 1000].copy()
    medium_df = valid_df[(valid_df['length'] >= 1000) & (valid_df['length'] <= 2500)].copy()
    long_df = valid_df[valid_df['length'] > 2500].copy()
    
    print(f"Available pool -> Short: {len(short_df)}, Medium: {len(medium_df)}, Long: {len(long_df)}")
    
    # Select articles (Fallback to whatever is available if not enough)
    selected_short = short_df.head(3)
    selected_medium = medium_df.head(4)
    selected_long = long_df.head(3)
    
    benchmark_set = pd.concat([selected_short, selected_medium, selected_long])
    
    # Save to a markdown file for easy manual copy/pasting
    out_path = os.path.join("reports", "selected_benchmark_articles.md")
    
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Selected Benchmark Articles\n\n")
        f.write("Use these exactly as the `[INSERT_ARTICLE_TEXT]` in your prompt.\n\n")
        
        for idx, row in benchmark_set.iterrows():
            category = "Short" if row['length'] < 1000 else "Medium" if row['length'] <= 2500 else "Long"
            f.write(f"## Article ID: `{row['id']}` ({category} - {row['length']} words)\n\n")
            
            # Print expected abstract for reference
            f.write(f"**Expected/Original Abstract (For Quality Scoring Reference):**\n")
            f.write(f"> {row[abstract_col]}\n\n")
            
            f.write(f"**Article Text (Copy this):**\n")
            f.write(f"```text\n{row[article_col]}\n```\n")
            f.write("---\n\n")
            
    print(f"Successfully selected {len(benchmark_set)} articles and saved to {out_path}.")

if __name__ == "__main__":
    select_articles()
