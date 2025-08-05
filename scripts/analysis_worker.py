import time
from IPython.display import clear_output

import os
from tensorflow.keras.utils import plot_model
import tensorflow as tf
import numpy as np
from numpy import newaxis

from deep_learning import (
    ConvolutedNeuralNetwork,
    LongShortTermMemoryNetwork,
    CombinedNeuralNetworks
)

from vectorizer import WordEmbeddingModel
from constants.configs import ( configs, num_runs, train_path, test_path,
    weights_path, results_path, prediction_path, embedding_path
)

physical_devices = tf.config.list_physical_devices('GPU')
try:
  # Disable all GPUS
  tf.config.set_visible_devices([], 'GPU')
  visible_devices = tf.config.get_visible_devices()
  for device in visible_devices:
    assert device.device_type != 'GPU'
except:
  # Invalid device or cannot modify virtual devices once initialized.
  pass


def create_vectorizer(train_path, test_path, vectorizer, embedding_path, dimensions, pred_dataset_path, network_type):
    vectorizers_path = '../vectorizers'
    vector = WordEmbeddingModel(
        train_dataset=train_path,
        test_dataset=test_path,
        class_qtd='3class',
        base_model=vectorizer,
        embedding_path=embedding_path,
        set_dimensions=dimensions,
    )

    vectorized = vector.vectorize()
    pred_vectorized = vector.prediction_only_vectorize(pred_dataset_path)
    vector.save(
        vectorized['train_vectors'],
        vectorized['train_labels'],
        vectorized['test_vectors'],
        vectorized['test_labels'],
        vectorizers_path,
        network_type
    )

    return (vectorized, pred_vectorized)
    # return vectorized

# def run_network(config, train_path, test_path, embedding_path, weights_path, pred_dataset_path):
#     vectorizer = config[0]
#     network_type = config[1]
#     dimensions = config[2]

#     vectorized, pred_vectorized = create_vectorizer(train_path, test_path, vectorizer, embedding_path, dimensions, pred_dataset_path, network_type)

#     # vectorized = create_vectorizer(train_path, test_path, vectorizer, embedding_path, dimensions, pred_dataset_path)

#     if network_type == 'cnn':
#         network = ConvolutedNeuralNetwork(
#             train_vectors=vectorized['train_vectors'],
#             train_labels=vectorized['train_labels'],
#             test_vectors=vectorized['test_vectors'],
#             test_labels=vectorized['test_labels'],
#             weight_filepath=weights_path,
#             vectorizing_time=vectorized['vectorizing_time']
#         )
#     elif network_type == 'lstm':
#         network = LongShortTermMemoryNetwork(
#             train_vectors=vectorized['train_vectors'],
#             train_labels=vectorized['train_labels'],
#             test_vectors=vectorized['test_vectors'],
#             test_labels=vectorized['test_labels'],
#             weight_filepath=weights_path,
#             vectorizing_time=vectorized['vectorizing_time']
#         )
#     elif network_type == 'mixed':
#         network = CombinedNeuralNetworks(
#             train_vectors=vectorized['train_vectors'],
#             train_labels=vectorized['train_labels'],
#             test_vectors=vectorized['test_vectors'],
#             test_labels=vectorized['test_labels'],
#             weight_filepath=weights_path,
#             vectorizing_time=vectorized['vectorizing_time']
#         )

#     network.train()
#     network.test()

#     # Debugging: Print metrics
#     print(f"Metrics after training and testing: {network.metrics}")

#     # Calculate overall metrics (macro-averaged)
#     # metrics = network.metrics
#     # overall_accuracy = sum(metrics[f'class_{i}']['accuracy'] for i in range(len(metrics) - 1)) / (len(metrics) - 1)
#     # overall_precision = sum(metrics[f'class_{i}']['precision'] for i in range(len(metrics) - 1)) / (len(metrics) - 1)
#     # overall_recall = sum(metrics[f'class_{i}']['recall'] for i in range(len(metrics) - 1)) / (len(metrics) - 1)
#     # overall_f1 = sum(metrics[f'class_{i}']['f1'] for i in range(len(metrics) - 1)) / (len(metrics) - 1)

#     print(f'Pred Vectors: {pred_vectorized}')
#     return (
#         network.vectorizing_time,
#         network.train_time,
#         overall_accuracy,
#         overall_precision,
#         overall_recall,
#         overall_f1,
#         network,
#         pred_vectorized['pred_vectors'],
#     )

def run_network(config, train_path, test_path, embedding_path, weights_path, pred_dataset_path, is_training=False):
    vectorizer = config[0]
    network_type = config[1]
    dimensions = config[2]

    vectorized, pred_vectorized = create_vectorizer(
        train_path, test_path, vectorizer, embedding_path, dimensions, pred_dataset_path, network_type
    )

    if network_type == 'cnn':
        network = ConvolutedNeuralNetwork(
            train_vectors=vectorized['train_vectors'],
            train_labels=vectorized['train_labels'],
            test_vectors=vectorized['test_vectors'],
            test_labels=vectorized['test_labels'],
            weight_filepath=weights_path,
            vectorizing_time=vectorized['vectorizing_time']
        )
    elif network_type == 'lstm':
        network = LongShortTermMemoryNetwork(
            train_vectors=vectorized['train_vectors'],
            train_labels=vectorized['train_labels'],
            test_vectors=vectorized['test_vectors'],
            test_labels=vectorized['test_labels'],
            weight_filepath=weights_path,
            vectorizing_time=vectorized['vectorizing_time']
        )
    elif network_type == 'mixed':
        network = CombinedNeuralNetworks(
            train_vectors=vectorized['train_vectors'],
            train_labels=vectorized['train_labels'],
            test_vectors=vectorized['test_vectors'],
            test_labels=vectorized['test_labels'],
            weight_filepath=weights_path,
            vectorizing_time=vectorized['vectorizing_time']
        )

    # Skip training and testing if is_training is False
    if is_training:
        network.train()
        network.test()

    print(f'Pred Vectors: {pred_vectorized}')
    return (
        network.vectorizing_time,
        network.train_time,
        None,  # Placeholder for overall_accuracy
        None,  # Placeholder for overall_precision
        None,  # Placeholder for overall_recall
        None,  # Placeholder for overall_f1
        network,
        pred_vectorized['pred_vectors'],
    )

# def run(num_runs, filepath, config, train_path, test_path, embedding_path, weights_path, pred_dataset_path):
#     all_results = []  # Collect results for all runs

#     for instance in range(num_runs):
#         print(f'Run {instance + 1} of {num_runs} of model: {config[1]}')
#         if os.path.exists(weights_path):
#             os.remove(weights_path)

#         results = run_network(config, train_path, test_path, embedding_path, weights_path, pred_dataset_path)

#         print(f'Results: {results}')
#         # Dynamically set the isolated_results_path based on config[0]
#         # if config[0] == 'Pt-BR_Word2Vec':
#         #     isolated_results_path = f"../results/isolated_results/{config[1]}/word2vec/{config[2]}"
#         # elif config[0] == 'Pt-BR_GloVe':
#         #     isolated_results_path = f"../results/isolated_results/{config[1]}/glove/{config[2]}"
#         # elif config[0] == 'Pt-BR_FastText':
#         #     isolated_results_path = f"../results/isolated_results/{config[1]}/fasttext/{config[2]}"
#         # else:
#         #     raise ValueError(f"Unknown vectorizer type: {config[0]}")

#         # line_results = [
#         #     str(config[0]),
#         #     str(config[2]),
#         #     str(config[1]),
#         #     str(instance),
#         #     str(results[0]),
#         #     str(results[1]),
#         #     str(results[2]),
#         #     str(results[3]),
#         #     str(results[4]),
#         #     str(results[5]),
#         # ]

#         # all_results.append(results[:6])  # Append all metrics for this run

#         line_results_pred = [
#            str(config[0]),
#            str(config[2]),
#            str(config[1]),
#         ]

#         # with open(os.path.join('../results/prediction/', 'results.csv'), 'a') as file:
#         #     file.write(','.join(line_results_pred))
#         #     file.write('\n')

#     # Calculate averages and standard deviations
#     # all_results = np.array(all_results)
#     # averages = np.mean(all_results, axis=0)
#     # std_devs = np.std(all_results, axis=0)

#     # Append averages to average.csv
#     # average_file_path = os.path.join(isolated_results_path, 'average2.csv')
#     # with open(average_file_path, 'a') as average_file:
#     #     average_line = [
#     #         config[0],  # Vectorizer
#     #         config[2],  # Dimensions
#     #         config[1],  # Classifier
#     #         'all',      # Round (indicating all runs)
#     #         averages[0],  # Average vectorizing_time
#     #         averages[1],  # Average train_time
#     #         averages[2],  # Average accuracy
#     #         averages[3],  # Average precision
#     #         averages[4],  # Average recall
#     #         averages[5],  # Average f1
#     #     ]
#     #     average_file.write(','.join(map(str, average_line)) + '\n')

#     # Append standard deviations to standard-deviation.csv
#     # std_dev_file_path = os.path.join(isolated_results_path, 'standard-deviation2.csv')
#     # with open(std_dev_file_path, 'a') as std_dev_file:
#     #     std_dev_line = [
#     #         config[0],  # Vectorizer
#     #         config[2],  # Dimensions
#     #         config[1],  # Classifier
#     #         'all',      # Round (indicating all runs)
#     #         std_devs[0],  # Std dev vectorizing_time
#     #         std_devs[1],  # Std dev train_time
#     #         std_devs[2],  # Std dev accuracy
#     #         std_devs[3],  # Std dev precision
#     #         std_devs[4],  # Std dev recall
#     #         std_devs[5],  # Std dev f1
#     #     ]
#     #     std_dev_file.write(','.join(map(str, std_dev_line)) + '\n')

#         # line_results_pred = [
#         #    str(config[0]),
#         #    str(config[2]),
#         #    str(config[1]),
#         #]
#         clear_output(wait=True)
#         return (results[6], results[7], line_results_pred)

def run(num_runs, filepath, config, train_path, test_path, embedding_path, weights_path, pred_dataset_path):
    all_results = []  # Collect results for all runs

    for instance in range(num_runs):
        print(f'Run {instance + 1} of {num_runs} of model: {config[1]}')
        if os.path.exists(weights_path):
            os.remove(weights_path)

        # Pass is_training=False to skip training and testing
        results = run_network(config, train_path, test_path, embedding_path, weights_path, pred_dataset_path, is_training=False)

        print(f'Results: {results}')
        line_results_pred = [
           str(config[0]),
           str(config[2]),
           str(config[1]),
        ]

        clear_output(wait=True)
        return (results[6], results[7], line_results_pred)

# print("Starts to run the analysis worker script...")
# # Start the timer
# start_time = time.time()

# ##### prediction_time = 0
# for config in configs:
#     print(f"!! Model: {config[1]}, Dimensions: {config[2]} !!")
#     # run(num_runs=num_runs,
#     #     filepath=results_path,
#     #     config=config,
#     #     train_path=train_path,
#     #     test_path=test_path,
#     #     embedding_path=embedding_path,
#     #     weights_path=weights_path,
#     #     pred_dataset_path=prediction_path)

#     network, pred_vectors, line_results_predicted = run(num_runs=num_runs,
#                                                         filepath=results_path,
#                                                         config=config,
#                                                         train_path=train_path,
#                                                         test_path=test_path,
#                                                         embedding_path=embedding_path,
#                                                         weights_path=weights_path,
#                                                         pred_dataset_path=prediction_path)
#     for iter in range(100):
#         reshaped_input = pred_vectors[iter][newaxis, :, :]
#         prediction_time = prediction_time + network.calculate_prediction_time(reshaped_input)

#     prediction_time = prediction_time / 100
#     line_results_predicted.append(str(prediction_time))
#     with open(os.path.join(f'{results_path}/prediction', 'result.csv'), 'a') as file:
#         file.write(','.join(line_results_predicted))
#         file.write('\n')
#     clear_output(wait=True)

# # End the timer
# end_time = time.time()

# # Calculate elapsed time in minutes
# elapsed_time_minutes = (end_time - start_time) / 60
# print(f"Analysis completed in {elapsed_time_minutes:.2f} minutes.")


# # vectorized, pred_vectorized = create_vectorizer(train_path, test_path, vectorizer, embedding_path, dimensions, pred_dataset_path)

print("Starts to run the analysis worker script...")
# Start the timer
start_time = time.time()

# Ensure the prediction results directory exists
os.makedirs(f'{results_path}/prediction', exist_ok=True)

for config in configs:
    print(f"------------ Model: {config[1]}, Embbeding: {config[0]}, Dimensions: {config[2]} ------------")
    
    # Initialize prediction_time
    prediction_time = 0

    # Run the model for the current configuration
    network, pred_vectors, line_results_predicted = run(
        num_runs=num_runs,
        filepath=results_path,
        config=config,
        train_path=train_path,
        test_path=test_path,
        embedding_path=embedding_path,
        weights_path=weights_path,
        pred_dataset_path=prediction_path
    )

    # Calculate prediction time for 100 iterations
    for iter in range(100):
        reshaped_input = pred_vectors[iter][newaxis, :, :]
        prediction_time += network.calculate_prediction_time(reshaped_input)

    # Average prediction time
    prediction_time /= 100
    line_results_predicted.append(str(prediction_time))

    # Write results to file
    with open(os.path.join(f'{results_path}/prediction', 'result.csv'), 'a') as file:
        file.write(','.join(line_results_predicted))
        file.write('\n')

    clear_output(wait=True)

# End the timer
end_time = time.time()

# Calculate elapsed time in minutes
elapsed_time_minutes = (end_time - start_time) / 60
print(f"Analysis completed in {elapsed_time_minutes:.2f} minutes.")