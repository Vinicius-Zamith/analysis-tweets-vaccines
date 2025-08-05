import os

configs = [
    # ('Pt-BR_Word2Vec', 'cnn', 50),
    # ('Pt-BR_Word2Vec', 'cnn', 100),
    # ('Pt-BR_Word2Vec', 'cnn', 300),
    # ('Pt-BR_Word2Vec', 'cnn', 600),
    # ('Pt-BR_Word2Vec', 'cnn', 1000),
    # # ('Pt-BR_Word2Vec', 'lstm', 50),
    # # ('Pt-BR_Word2Vec', 'lstm', 100),
    # ('Pt-BR_Word2Vec', 'lstm', 300),
    # ('Pt-BR_Word2Vec', 'lstm', 600),
    # ('Pt-BR_Word2Vec', 'lstm', 1000),
    # # ('Pt-BR_Word2Vec', 'mixed', 50),
    # # ('Pt-BR_Word2Vec', 'mixed', 100),
    # ('Pt-BR_Word2Vec', 'mixed', 300),
    # ('Pt-BR_Word2Vec', 'mixed', 600),
    # ('Pt-BR_Word2Vec', 'mixed', 1000),
    # ('Pt-BR_GloVe', 'cnn', 50),
    # ('Pt-BR_GloVe', 'cnn', 100),
    # ('Pt-BR_GloVe', 'cnn', 300),
    # ('Pt-BR_GloVe', 'cnn', 600),
    ('Pt-BR_GloVe', 'cnn', 1000),
    # ('Pt-BR_GloVe', 'lstm', 50),
    # ('Pt-BR_GloVe', 'lstm', 100),
    # ('Pt-BR_GloVe', 'lstm', 300),
    # ('Pt-BR_GloVe', 'lstm', 600),
    ('Pt-BR_GloVe', 'lstm', 1000),
    # # ('Pt-BR_GloVe', 'mixed', 50),
    # # ('Pt-BR_GloVe', 'mixed', 100),
    # ('Pt-BR_GloVe', 'mixed', 300),
    # ('Pt-BR_GloVe', 'mixed', 600),
    ('Pt-BR_GloVe', 'mixed', 1000),
    # # ('Pt-BR_FastText', 'cnn', 50),
    # # ('Pt-BR_FastText', 'cnn', 100),
    # ('Pt-BR_FastText', 'cnn', 300),
    # ('Pt-BR_FastText', 'cnn', 600),
    # ('Pt-BR_FastText', 'cnn', 1000),
    # # ('Pt-BR_FastText', 'lstm', 50),
    # # ('Pt-BR_FastText', 'lstm', 100),
    # ('Pt-BR_FastText', 'lstm', 300),
    # ('Pt-BR_FastText', 'lstm', 600),
    # ('Pt-BR_FastText', 'lstm', 1000),
    # # ('Pt-BR_FastText', 'mixed', 50),
    # # ('Pt-BR_FastText', 'mixed', 100),
    # ('Pt-BR_FastText', 'mixed', 300),
    # ('Pt-BR_FastText', 'mixed', 600),
    # ('Pt-BR_FastText', 'mixed', 1000),
]

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

train_path = os.path.join(base_dir, 'datasets', 'training.csv')
test_path = os.path.join(base_dir, 'datasets', 'testing.csv')
weights_path = os.path.join(base_dir, 'weights', 'weights.h5')
results_path = os.path.join(base_dir, 'results')
prediction_path = os.path.join(base_dir, 'datasets', 'df_prediction.csv')
embedding_path = os.path.join(base_dir, 'embeddings')

num_runs = 100