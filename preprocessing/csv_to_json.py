import csv
import json

def csv_to_json(csv_file_path, json_file_path):
    with open(csv_file_path, mode='r', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        rows = list(reader)
    with open(json_file_path, mode='w', encoding='utf-8') as jsonfile:
        json.dump(rows, jsonfile, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    csv_file = "may_july_chunk_381.csv"
    json_file = "may_july_chunk_381.json"
    csv_to_json(csv_file, json_file)
