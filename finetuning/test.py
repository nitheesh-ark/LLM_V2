from datasets import load_from_disk
import json

dataset = load_from_disk("datasets/processed/train")

print("Total samples:", len(dataset))
print("Columns:", dataset.column_names)

print(json.dumps(dataset[0], indent=1, ensure_ascii=False))