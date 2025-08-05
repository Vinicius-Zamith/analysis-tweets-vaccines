import pandas as pd
import os
from sklearn.model_selection import train_test_split

csv_file_path = '../csvs/tweets.csv'
dataset = pd.read_csv(csv_file_path, encoding='utf-8')[['classificacao', 'text', 'id']]
print(dataset.columns)
cleaned_unified_dataset = dataset[['classificacao', 'id', 'text']]

train, test = train_test_split(
    cleaned_unified_dataset,
    test_size=0.25,
    random_state=42,
    shuffle=True
)

# Use the correct base directory path
base_dir = os.path.dirname(csv_file_path)
train_path = os.path.join(base_dir, 'dataset_training.csv')
test_path = os.path.join(base_dir, 'dataset_testing.csv')

train.to_csv(train_path, index=False)
test.to_csv(test_path, index=False)