import json
import os
import joblib
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np



def create_embeddings(text_list, batch_size=50):
  all_embeddings = []
  # Split text_list into smaller batches to prevent Ollama runner crashes
  for i in range(0, len(text_list), batch_size):
    batch = text_list[i : i + batch_size]
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={"model": "bge-m3", "input": batch},
    )
    response_data = r.json()
    if "embeddings" not in response_data:
      raise RuntimeError(f"Ollama API Error: {response_data}")
    all_embeddings.extend(response_data["embeddings"])
  return all_embeddings


jsons = os.listdir("jsons")
my_dict = []
chunk_id = 0

for json_file in jsons:
  with open(f"jsons/{json_file}", "r", encoding="utf-8") as f:
    data = json.load(f)
  print(f"Creating Embeddings for {json_file}")

  texts = [c["text"] for c in data["chunks"]]
  embeddings = create_embeddings(texts, batch_size=50)

  for i, chunk in enumerate(data["chunks"]):
    chunk["chunk_id"] = chunk_id
    chunk_id += 1
    chunk["embeddings"] = embeddings[i]
    my_dict.append(chunk)
    


df =pd.DataFrame.from_records(my_dict)

joblib.dump(df, 'embeddings.joblib')  # Save the DataFrame to a file
# print(df)
