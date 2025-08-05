import pandas as pd
import os

csv_paths = [
    ('cnn', 'fasttext', '50', 'BR_FastText'),
    ('cnn', 'fasttext', '100', 'BR_FastText'),
    ('cnn', 'fasttext', '300', 'BR_FastText'),
    ('cnn', 'fasttext', '600', 'BR_FastText'),
    ('cnn', 'fasttext', '1000', 'BR_FastText'),
    ('cnn', 'glove', '50', 'Pt-BR_GloVe'),
    ('cnn', 'glove', '100', 'Pt-BR_GloVe'),
    ('cnn', 'glove', '300', 'Pt-BR_GloVe'),
    ('cnn', 'glove', '600', 'Pt-BR_GloVe'),
    ('cnn', 'glove', '1000', 'Pt-BR_GloVe'),
    ('cnn', 'word2vec', '50', 'Pt-BR_Word2Vec'),
    ('cnn', 'word2vec', '100', 'Pt-BR_Word2Vec'),
    ('cnn', 'word2vec', '300', 'Pt-BR_Word2Vec'),
    ('cnn', 'word2vec', '600', 'Pt-BR_Word2Vec'),
    ('cnn', 'word2vec', '1000', 'Pt-BR_Word2Vec'),
    ('lstm', 'fasttext', '50', 'BR_FastText'),
    ('lstm', 'fasttext', '100', 'BR_FastText'),
    ('lstm', 'fasttext', '300', 'BR_FastText'),
    ('lstm', 'fasttext', '600', 'BR_FastText'),
    ('lstm', 'fasttext', '1000', 'BR_FastText'),
    ('lstm', 'glove', '50', 'Pt-BR_GloVe'),
    ('lstm', 'glove', '100', 'Pt-BR_GloVe'),
    ('lstm', 'glove', '300', 'Pt-BR_GloVe'),
    ('lstm', 'glove', '600', 'Pt-BR_GloVe'),
    ('lstm', 'glove', '1000', 'Pt-BR_GloVe'),
    ('lstm', 'word2vec', '50', 'Pt-BR_Word2Vec'),
    ('lstm', 'word2vec', '100', 'Pt-BR_Word2Vec'),
    ('lstm', 'word2vec', '300', 'Pt-BR_Word2Vec'),
    ('lstm', 'word2vec', '600', 'Pt-BR_Word2Vec'),
    ('lstm', 'word2vec', '1000', 'Pt-BR_Word2Vec'),
    ('mixed', 'fasttext', '50', 'BR_FastText'),
    ('mixed', 'fasttext', '100', 'BR_FastText'),
    ('mixed', 'fasttext', '300', 'BR_FastText'),
    ('mixed', 'fasttext', '600', 'BR_FastText'),
    ('mixed', 'fasttext', '1000', 'BR_FastText'),
    ('mixed', 'glove', '50', 'Pt-BR_GloVe'),
    ('mixed', 'glove', '100', 'Pt-BR_GloVe'),
    ('mixed', 'glove', '300', 'Pt-BR_GloVe'),
    ('mixed', 'glove', '600', 'Pt-BR_GloVe'),
    ('mixed', 'glove', '1000', 'Pt-BR_GloVe'),
    ('mixed', 'word2vec', '50', 'Pt-BR_Word2Vec'),
    ('mixed', 'word2vec', '100', 'Pt-BR_Word2Vec'),
    ('mixed', 'word2vec', '300', 'Pt-BR_Word2Vec'),
    ('mixed', 'word2vec', '600', 'Pt-BR_Word2Vec'),
    ('mixed', 'word2vec', '1000', 'Pt-BR_Word2Vec'),
]

metrics_path = ['vector_time (s)','train_time (s)', 'accuracy', 'precision', 'recall' ,'f1']
experiments_tests = '../results/isolated_results'

for path in csv_paths:
    result_path = f'{experiments_tests}/{path[0]}/{path[1]}/{path[2]}'
    print(f'Creating results for {path[0]} model, {path[1]} vectorizer and {path[2]} dimension')

    for metric in metrics_path:
        print(f'-------- Reading {metric} ------')

        current_max = 0
        current_min = 100000000000000
        metric_rows = pd.read_csv(f'{result_path}/run.csv')[[metric]].values

        for metric_value in metric_rows:
            current_max = max(current_max, metric_value[0])
            current_min = min(current_min, metric_value[0])
        
        print(f'Biggest value: {current_max}')
        print(f'Lowest value: {current_min}')

        average = pd.read_csv(f'{result_path}/average.csv')[[metric]].values
        standard_deviation = pd.read_csv(f'{result_path}/standard-deviation.csv')[[metric]].values

        results = [
            str(path[3]),
            str(path[2]),
            str(path[0]),
            str(current_max),
            str(current_min),
            str(average[0][0]),
            str(standard_deviation[0][0])
        ]

        with open(os.path.join(f'../results/{metric}', f'results.csv'), 'a') as file:
            file.write(','.join(results))
            file.write('\n')