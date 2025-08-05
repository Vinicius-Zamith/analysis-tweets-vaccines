import csv

def update_csv_header(input_file, output_file):
    try:
        with open(input_file, mode='r', encoding='utf-8-sig') as infile:  # Use utf-8-sig to handle BOM
            csv_reader = csv.DictReader(infile, delimiter=';')
            new_header = {'ANALISE': 'classificacao', 'ID': 'id', 'TEXT': 'text'}
            
            # Check for missing keys
            missing_keys = [key for key in new_header if key not in csv_reader.fieldnames]
            if missing_keys:
                raise ValueError(f"Missing columns in input file: {missing_keys}")
            
            with open(output_file, mode='w', encoding='utf-8', newline='') as outfile:
                csv_writer = csv.DictWriter(outfile, fieldnames=new_header.values())
                csv_writer.writeheader()
                
                for row in csv_reader:
                    new_row = {new_header[key]: row[key] for key in new_header}
                    csv_writer.writerow(new_row)
        
        print(f"Header updated successfully. Output saved to {output_file}")
        return output_file
    except Exception as e:
        print(f"Error update_csv_header: {e}")