import pandas as pd

def fix_classificacao(input_file, output_file):
    try:
        # Read the CSV file
        df = pd.read_csv(input_file, encoding='utf-8')
        
        # Replace missing or invalid values with 1
        df['classificacao'] = pd.to_numeric(df['classificacao'], errors='coerce')  # Convert to numeric, setting invalid values to NaN
        df['classificacao'] = df['classificacao'].fillna(1).astype(int)  # Fill NaN with 1 and convert to int
        
        # Save the updated DataFrame to a new CSV file
        df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"Fixed classificacao column successfully. Output saved to {output_file}")
    except Exception as e:
        print(f"Error fix_classification: {e}")

if __name__ == "__main__":
    # Replace these with the paths to your input and output files
    input_csv = '/Users/viniciuszamith/Desktop/Personal/traffic_events_detection_dl_llm/csvs/cleaned_classified_tweets.csv'
    output_csv = '/Users/viniciuszamith/Desktop/Personal/traffic_events_detection_dl_llm/tweets.csv'
    fix_classificacao(input_csv, output_csv)