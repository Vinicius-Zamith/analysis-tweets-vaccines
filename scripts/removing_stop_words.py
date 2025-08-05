import os
import pandas as pd
import numpy as np
import re
import emoji
import string
from nltk.corpus import stopwords
from nltk.tokenize import TweetTokenizer
from collections import Counter

# Initialize tokenizer and stopwords
tt = TweetTokenizer()
stpwrds = stopwords.words('portuguese') + list(string.punctuation)

# File paths
csv_file_path = '../csvs/tweets.csv'

# Read and preprocess tweets
df = pd.read_csv(csv_file_path, encoding='utf-8')[['text', 'id']]
df_tokenized = df.copy()
df_tokenized['text'] = df_tokenized['text'].apply(tt.tokenize)
df_tokenized['text'] = df_tokenized['text'].apply(lambda row: [w.lower() for w in row if w.lower() not in stpwrds])
df_tokenized['text'] = df_tokenized['text'].apply(lambda row: [emoji.replace_emoji(w, '') for w in row])
df_tokenized['text'] = df_tokenized['text'].apply(lambda row: [re.sub('@|#|(http\S+)', '', w) for w in row])
df_tokenized['text'] = df_tokenized['text'].apply(lambda row: [w for w in row if w != ''])
df_sentences = df_tokenized.copy()
df_sentences['text'] = df_tokenized['text'].apply(lambda row: ' '.join(row))
df_sentences.to_csv('../csvs/df_tweets.csv', index=False)

len(df.index)
Counter(" ".join(df['text']).split()).most_common(20)
print('Total de tweets do público geral após o pré-processamento:', len(df_sentences.index))
