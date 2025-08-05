import numpy as np
import pandas as pd
import os

df_dataset = pd.read_csv('../csvs/df_tweets.csv')

# Extract the 'id' column as a list
df_list_ids = df_dataset['id'].to_list()

prediction_tweets_number = 100

# Convert the list of IDs back to a DataFrame
df_pred_list_ids = pd.DataFrame({'id': df_list_ids})

# Reset the index of the DataFrame
df_pred_list_ids.reset_index(drop=True, inplace=True)

# Randomly select prediction indexes
selected_prediction_indexes = np.random.choice(df_pred_list_ids.index, prediction_tweets_number, replace=False)

# Extract the selected IDs
list_ids_pred = df_pred_list_ids.loc[selected_prediction_indexes]['id'].to_list()

# Filter the dataset for the selected IDs
pred_dataset = df_dataset[df_dataset['id'].isin(list_ids_pred)]

# Save the prediction dataset to a CSV file
prediction_path = os.path.join('../csvs', 'prediction_dataset.csv')
pred_dataset.to_csv(prediction_path, index=False)