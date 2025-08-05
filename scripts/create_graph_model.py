import os
from constants.configs import configs, train_path, test_path, weights_path, prediction_path, embedding_path

from analysis_worker import create_vectorizer

from deep_learning import (
    ConvolutedNeuralNetwork,
    LongShortTermMemoryNetwork,
    CombinedNeuralNetworks
)

from tensorflow.keras.utils import plot_model

for config in configs:
    print("Running configuration: {}".format(config))
    vectorizer = config[0]
    network_type = config[1]
    dimensions = config[2]

    # Create the directory for the graph if it doesn't exist
    graph_dir = f"../graphs/{network_type}"
    os.makedirs(graph_dir, exist_ok=True)

    # # vectorized, pred_vectorized = create_vectorizer(train_path, test_path, vectorizer, embedding_path, dimensions, pred_dataset_path)
    vectorized = create_vectorizer(train_path, test_path, vectorizer, embedding_path, dimensions, prediction_path)

    if network_type == "cnn":
        network = ConvolutedNeuralNetwork(
            train_vectors=vectorized['train_vectors'],
            train_labels=vectorized['train_labels'],
            test_vectors=vectorized['test_vectors'],
            test_labels=vectorized['test_labels'],
            weight_filepath=weights_path,
            vectorizing_time=vectorized['vectorizing_time']
        )
    elif network_type == "lstm":
        network = LongShortTermMemoryNetwork(
            train_vectors=vectorized['train_vectors'],
            train_labels=vectorized['train_labels'],
            test_vectors=vectorized['test_vectors'],
            test_labels=vectorized['test_labels'],
            weight_filepath=weights_path,
            vectorizing_time=vectorized['vectorizing_time']
        )
    elif network_type == "mixed":
        network = CombinedNeuralNetworks(
            train_vectors=vectorized['train_vectors'],
            train_labels=vectorized['train_labels'],
            test_vectors=vectorized['test_vectors'],
            test_labels=vectorized['test_labels'],
            weight_filepath=weights_path,
            vectorizing_time=vectorized['vectorizing_time']
        )
    else:
        raise ValueError(f"Unknown network type: {network_type}")

    plot_model(network.model, to_file=f"{graph_dir}/model_plot_mixed.png", show_shapes=True, show_layer_names=False)