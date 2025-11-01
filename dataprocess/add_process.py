import json

def read_jsonl(input_path):
  lines = []
  with open(input_path, 'r', encoding='utf-8') as f:
    for line in f:
      lines.append(json.loads(line))
  return lines

def read_json(input_path):
  with open(input_path, 'r', encoding='utf-8') as f:
    lines = json.load(f)
    return lines

def write_jsonl(lines, output_path):
  with open(output_path, 'w', encoding='utf-8') as f:
    for line in lines:
      f.write(json.dumps(line, ensure_ascii=False) + '\n')

def write_json(lines, output_path):
  with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(lines, f, ensure_ascii=False, indent=4)

import os
file_list = ["test_data.json", "train_split.json", "valid_data.json"]
folder_path = "dataset/nyt"
for file in file_list:
  path = os.path.join(folder_path, file)
  output_path = os.path.join(folder_path, f"add_convert_{file}")
  write_json(read_jsonl(path), output_path)