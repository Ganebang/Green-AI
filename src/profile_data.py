import datasets
import numpy as np

def profile_pubmed_data(num_rows=100):
    print("--------------------------------------------------")
    print(" WORKSHEET A - DATA PROFILE ANSWERS ")
    print("--------------------------------------------------\n")
    
    import pandas as pd
    
    # Load the dataset
    dataset = datasets.load_dataset("ccdv/pubmed-summarization", split=f"train[:{num_rows}]")
    
    # Convert to DataFrame to add the incremental ID
    df = pd.DataFrame(dataset)
    # Insert an incremental 'id' column as the first column
    df.insert(0, 'id', [f"P-{str(i).zfill(5)}" for i in range(1, len(df) + 1)])
    
    article_col = 'article' if 'article' in df.columns else df.columns[1]
    abstract_col = 'abstract' if 'abstract' in df.columns else df.columns[2]
    
    # Calculate lengths in characters (as requested by Worksheet A)
    article_lengths_chars = [len(str(text)) for text in dataset[article_col]]
    abstract_lengths_chars = [len(str(text)) for text in dataset[abstract_col]]
    
    # Calculate lengths in words for data quality checks
    article_lengths_words = [len(str(text).split()) for text in dataset[article_col]]
    abstract_lengths_words = [len(str(text).split()) for text in dataset[abstract_col]]
    
    avg_article_len_chars = np.mean(article_lengths_chars)
    avg_abstract_len_chars = np.mean(abstract_lengths_chars)
    
    # Identify Data Quality Issues
    empty_articles = sum(1 for length in article_lengths_words if length == 0)
    abnormally_short = sum(1 for length in article_lengths_words if 0 < length < 50)
    abstract_longer_than_article = sum(1 for art_len, abs_len in zip(article_lengths_words, abstract_lengths_words) if abs_len > art_len)
    
    print("Q: How many rows did you load?")
    print(f"A: {len(dataset)} rows.\n")
    
    print("Q: What are the columns?")
    print(f"A: {list(df.columns)}\n")
    
    print("Q: What is the average article length in characters?")
    print(f"A: {avg_article_len_chars:.2f} characters.\n")
    
    print("Q: What is the average abstract length in characters?")
    print(f"A: {avg_abstract_len_chars:.2f} characters.\n")
    
    print("Q: What data quality issues do you observe?")
    print(f"A: I observe {empty_articles} empty articles, {abnormally_short} abnormally short articles (<50 words), "
          f"and {abstract_longer_than_article} instances where the abstract is longer than the article text itself, "
          "which means there is noise/corrupted data in the dataset.\n")
    
    print("Q: What could become expensive if scaled to 10k articles?")
    print("A: 1. API Token Costs: Summarizing 10k long articles will consume millions of input tokens, which can be very expensive with paid LLMs.\n"
          "   2. Compute Time: Calculating embeddings for 10k heavily-chunked articles for semantic search will be extremely slow on local CPUs.\n"
          "   3. Energy (CO2): Running deep learning operations at that scale locally will significantly increase energy consumption and emissions.\n")
    print("--------------------------------------------------\n")
    
    return dataset

if __name__ == "__main__":
    profile_pubmed_data(100)
