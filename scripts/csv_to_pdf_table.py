import pandas as pd
from fpdf import FPDF

metrics = ['prediction']

for metric in metrics:
    path = f'../results/{metric}'
    # Load the CSV file into a DataFrame
    csv_path = f'{path}/results.csv'
    df = pd.read_csv(csv_path)

    # Strip spaces from column names
    df.columns = df.columns.str.strip()

    # Replace values in the "Modelo" column
    modelo_dict = {
        "cnn": "CNN",
        "lstm": "LSTM",
        "mixed": "CNN+LSTM"
    }
    df["Modelo"] = df["Modelo"].replace(modelo_dict)

    # Replace values in the "Vetorizador" column
    vetorizador_dict = {
        "Pt-BR_FastText": "FastText",
        "Pt-BR_GloVe": "GloVe",
        "Pt-BR_Word2Vec": "Word2Vec"
    }
    df["Vetorizador"] = df["Vetorizador"].replace(vetorizador_dict)

    # Multiply numeric columns by 100 and round to 2 decimal places
    numeric_columns = ["Tempo (s)"]
    df[numeric_columns] = df[numeric_columns].apply(lambda x: x.round(6))

    # Reorder numeric columns
    new_column_order = ["Modelo", "Vetorizador", "Dimensao", "Tempo (s)"]
    df = df[new_column_order]

    # Group by "Modelo" and sort
    df = df.sort_values(by=["Modelo", "Vetorizador", "Dimensao"])

    # Create a PDF class
    class PDF(FPDF):
        def header(self):
            self.set_font("Arial", size=10)
            self.cell(0, 8, "Results Table", align="C", ln=True)

        def footer(self):
            self.set_y(-10)
            self.set_font("Arial", size=8)
            self.cell(0, 8, f"Page {self.page_no()}", align="C")

    # Initialize PDF
    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=10)
    pdf.add_page()
    pdf.set_font("Arial", size=8)

    # Add table headers
    pdf.set_fill_color(200, 220, 255)
    pdf.set_text_color(0)
    pdf.set_draw_color(128, 0, 0)
    pdf.set_line_width(0.3)
    pdf.set_font("Arial", style="B", size=8)

    # Adjust column widths to fit all content
    cell_widths = [25, 20, 25, 25]  # Adjusted for the 4 columns
    for i, col in enumerate(df.columns):
        pdf.cell(cell_widths[i], 6, col, border=1, align="C", fill=True)
    pdf.ln()

    # Add table rows with reduced row height
    pdf.set_font("Arial", size=8)
    for index, row in df.iterrows():
        for i, col in enumerate(df.columns):
            pdf.cell(cell_widths[i], 5, str(row[col]), border=1, align="C")  # Reduced row height to 5
        pdf.ln()

    # Save the PDF
    output_path = f"{path}/results_table.pdf"
    pdf.output(output_path)
    print(f"PDF saved to {output_path}")