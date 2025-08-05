import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

model_dict = {
    "cnn": "CNN",
    "lstm": "LSTM",
    "mixed": "CNN + LSTM",
}

vetorizer_dict = {
    "Pt-BR_Word2Vec": "Word2Vec",
    "Pt-BR_GloVe": "GloVe",
    "Pt-BR_FastText": "FastText",
}

metrics_dict = {
    "prediction": "Tempo de predição (s) média",
}

metrics = list(metrics_dict.keys())

for metric in metrics:
    print(f"Processing results for: {metric}")
    # Configurações estéticas do seaborn
    sns.set(style="whitegrid", palette="muted", font_scale=1.1)

    # Carrega o CSV
    df = pd.read_csv(f"../results/{metric}/results.csv")  # Altere para o caminho correto

    # Replace vetorizer values using the dictionary
    df["vetorizer"] = df["vetorizer"].replace(vetorizer_dict)

    # Garante ordenação correta das dimensões
    df["dimensions"] = df["dimensions"].astype(int)
    df = df.sort_values("dimensions")

    # Cria uma coluna para identificar combinação de modelo e embedding
    df["model+vectorizer"] = df["classifier"] + " + " + df["vetorizer"]

    # Handle prediction metric separately
    if metric == "prediction":
        for model in df["classifier"].unique():
            df_model = df[df["classifier"] == model]

            plt.figure(figsize=(12, 6))
            for label, group in df_model.groupby("model+vectorizer"):
                plt.plot(group["dimensions"], group["prediction"], marker='o', label=label)

            y_min = max(0, df_model["prediction"].min() - 0.010)
            y_max = df_model["prediction"].max() * 1.1
            plt.ylim(y_min, y_max)

            plt.title(f"Tempo de Predição vs Dimensão do vetor - {model_dict[model]}")
            plt.xlabel("Dimensão do vetor")
            plt.ylabel("Tempo de Predição (s)")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()

            # Save the graph for prediction
            pred_graph_path = f"../graphs/line-graph/{model}/line_prediction_{metric}_{model}.png"
            plt.savefig(pred_graph_path)
            print(f"Saved prediction line graph for {model} to {pred_graph_path}")

            # Close the plot to avoid overlapping
            plt.close()
    else:
        # # ========== GRÁFICO DE LINHAS PARA MÉDIA ==========
        for model in df["classifier"].unique():
            # Filtra o DataFrame para o modelo atual
            df_model = df[df["classifier"] == model]

            # Plot for average
            plt.figure(figsize=(12, 6))
            for label, group in df_model.groupby("model+vectorizer"):
                plt.plot(group["dimensions"], group["average"], marker='o', label=label)

            # Ajusta os limites do eixo Y para 10% acima e abaixo
            y_min = df_model["average"].min() * 0.9
            y_max = df_model["average"].max() * 1.1
            plt.ylim(y_min, y_max)

            plt.title(f"Média vs Dimensão do vetor - {model_dict[model]}")
            plt.xlabel("Dimensão do vetor")
            plt.ylabel(f"{metrics_dict[metric]}")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()

            # Save the graph for average
            avg_graph_path = f"../graphs/line-graph/{model}/line_average_{metric}_{model}.png"
            plt.savefig(avg_graph_path)
            print(f"Saved average line graph for {model} to {avg_graph_path}")

            # Close the plot to avoid overlapping
            plt.close()

            # # ========== GRÁFICO DE LINHAS PARA DESVIO PADRÃO ==========
            plt.figure(figsize=(12, 6))
            for label, group in df_model.groupby("model+vectorizer"):
                plt.plot(group["dimensions"], group["standard-deviation"], marker='o', label=label)

            # Ajusta os limites do eixo Y para 10% acima e abaixo
            y_min = df_model["standard-deviation"].min() * 0.9
            y_max = df_model["standard-deviation"].max() * 1.1
            plt.ylim(y_min, y_max)

            plt.title(f"Desvio Padrão vs Dimensão do vetor - {model_dict[model]}")
            plt.xlabel("Dimensão do vetor")
            plt.ylabel("Desvio Padrão")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()

            # Save the graph for standard deviation
            std_graph_path = f"../graphs/line-graph/{model}/line_stddev_{metric}_{model}.png"
            plt.savefig(std_graph_path)
            print(f"Saved standard deviation line graph for {model} to {std_graph_path}")

            # Close the plot to avoid overlapping
            plt.close()