import pandas as pd
import unicodedata

# File paths
input_file = '../csvs/tweets.csv'
output_file = '../csvs/fixed_tweets.csv'

# Function to normalize text
def normalize_text(text):
    if isinstance(text, str):
        return unicodedata.normalize('NFKD', text).encode('utf-8', 'ignore').decode('utf-8')
    return text

# Read the CSV file with proper encoding
df = pd.read_csv(input_file, encoding='utf-8-sig', sep=';')

# Normalize all string columns
for column in df.select_dtypes(include=['object']).columns:
    df[column] = df[column].apply(normalize_text)

# Save the file with correct encoding and ensure no BOM
df.to_csv(output_file, encoding='utf-8', index=False, sep=';')

print(f"File saved successfully to {output_file}")