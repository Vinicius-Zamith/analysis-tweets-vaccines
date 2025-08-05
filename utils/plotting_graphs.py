import pandas as pd
import matplotlib.pyplot as plt
import os

# File paths
csv_file_path = '../csvs/tweets.csv'
graphs_dir = '../graphs'

# Ensure the graphs directory exists
os.makedirs(graphs_dir, exist_ok=True)

# Read and preprocess tweets
dataset = pd.read_csv(csv_file_path, encoding='utf-8')[['text', 'id']]

dataset['word_count'] = dataset['text'].apply(lambda x: len(str(x).split(' ')))

# Plot and save the first histogram
plt.figure()
dataset['word_count'].plot.hist(bins=20)
plt.title('Word Count Histogram')
plt.xlabel('Word Count')
plt.ylabel('Frequency')
plt.savefig(os.path.join(graphs_dir, 'word_count_histogram.png'))
plt.close()

# Plot and save the cumulative histogram
plt.figure()
dataset['word_count'].plot.hist(cumulative=True, bins=20, density=True)
plt.title('Cumulative Word Count Histogram')
plt.xlabel('Word Count')
plt.ylabel('Cumulative Density')
plt.savefig(os.path.join(graphs_dir, 'cumulative_word_count_histogram.png'))
plt.close()