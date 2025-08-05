import pandas as pd

def updating_classification_values(input_file, output_file):
    try:
        # Read the CSV file with error handling for malformed rows
        df = pd.read_csv(input_file, encoding='utf-8', on_bad_lines='skip')
        
        # Normalize the classificacao column: strip spaces and convert to lowercase
        df['classificacao'] = df['classificacao'].str.strip().str.lower()
        
        # Map the classificacao values
        mapping = {'positivo': 2, 'neutro': 1, 'negativo': 0}
        df['classificacao'] = df['classificacao'].map(mapping)
        
        # Save the updated DataFrame to a new CSV file
        df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"Updated classificacao column successfully. Output saved to {output_file}")
        return output_file
    except Exception as e:
        print(f"Error updating_classification_values: {e}")

if __name__ == "__main__":
    # Replace these with the paths to your input and output files
    input_csv = '/Users/viniciuszamith/Desktop/Personal/traffic_events_detection_dl_llm/csvs/processed_tweets.csv'
    output_csv = '/Users/viniciuszamith/Desktop/Personal/traffic_events_detection_dl_llm/cleaned_classified_tweets.csv'
    updating_classification_values(input_csv, output_csv)