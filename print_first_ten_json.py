import json

with open('node.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

for obj in data[:10]:
    print(obj)