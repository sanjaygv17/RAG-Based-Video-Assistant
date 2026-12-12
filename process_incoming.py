from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
import requests
import joblib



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


def inferance(prompt):
   r= requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False,
        },
    )
   return r.json()


df = joblib.load('embeddings.joblib')  # Load the DataFrame from the file
incoming_query = input("Enter your query: ")
question_embeddings=create_embeddings([incoming_query], batch_size=10)

# print(f"Question Embeddings: {question_embeddings}")



similarities = cosine_similarity(np.vstack(df["embeddings"]), question_embeddings).flatten()

# print(f"Similarities: {similarities}")

top_result= 3

max_index = similarities.argsort()[::-1][:top_result]  # Get indices of top 3 similar chunks

# print(f"Top 3 similar chunks: {max_index}")

new_df=df.loc[max_index]

promt=f'''Here are the video chunks contaning video['title'],video['number'],video['text'] videos[start] vidoes[end]
{new_df[["title","number","text", "start", "end"]].to_json(orient="records")}
---------------
{incoming_query} 
User asked this question related to this video chunks, you have to answer where and how much content is tought where (in which video and at what time stamp) and guide the user to go to that particular video.if user asks unrelated questions ,tell him that you can only answer the realted quetions '''

with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(promt)

response = inferance(promt)
print(f"Response: {response['response']}")
