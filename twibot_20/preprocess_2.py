import torch
from tqdm import tqdm
from dataset_tool import fast_merge
import numpy as np
from transformers import pipeline
import os
import pathlib
import json

user,tweet=fast_merge(dataset="Twibot-20", server_id="local")

user_text=list(user['description'])
tweet_text = [text for text in tweet.text]
each_user_tweets = np.load('./processed_data/each_user_tweets.npy', allow_pickle=True).item()

device_id = 0 if torch.cuda.is_available() else -1
feature_extract=pipeline('feature-extraction',model='roberta-base',tokenizer='roberta-base',device=device_id,padding=True, truncation=True,max_length=50, add_special_tokens = True)

def Des_embbeding():
        print('Running des_embedding...')

        tensor_path = "./processed_data/des_tensor.pt"
        if os.path.exists(tensor_path):
            print(f"{tensor_path} already exists. Skipping embedding.")
            return

        des_embeds = []
        for desc in tqdm(user_text):
            if desc is None or desc == '':
                des_embeds.append(torch.zeros(768, dtype=torch.float32))
            else:
                with torch.no_grad():
                    output = feature_extract(desc)
                    hidden_states = torch.tensor(output[0], dtype=torch.float32)
                    emb = hidden_states.mean(dim=0)
                    des_embeds.append(emb)

        des_tensor=torch.stack(des_embeds,0)
        torch.save(des_tensor, tensor_path)
        print('Completed des_embedding. Saved des_tensor.pt')

def tweets_embedding(resume=True, checkpoint_every=20000):
    """
    Incrementally builds tweets_tensor.pt.
    Parameters:
    - resume: If True, resumes from the last checkpoint.
    - checkpoint_every: Saves progress every N users.
    """
    chk_data = "./processed_data/tweets_partial.pt"
    chk_state = "./processed_data/tweets_state.json"

    print("tweets_embedding...")
    tensor_path = "./processed_data/tweets_tensor.pt"
    if os.path.exists(tensor_path):
        print(f"tweets_tensor.pt already exists at {tensor_path}. Skipping embedding.")
        return

    if resume and os.path.exists(chk_state) and os.path.exists(chk_data):
        with open(chk_state) as f:
            start_idx = json.load(f)["start_idx"]
        # Load as tensor, then convert to list
        user_tweet_embeddings = list(torch.load(chk_data).unbind(0))
        print(f"Resuming at index {start_idx} (have {len(user_tweet_embeddings)} users)")
    else:
        start_idx = 0
        user_tweet_embeddings = []
        print("Starting from scratch")

    for i in tqdm(range(start_idx, len(each_user_tweets))):
        tweet_ids = each_user_tweets[i]
        if not tweet_ids:
            user_tweet_emb = torch.zeros(768, dtype=torch.float32)
        else:
            user_tweet_emb = torch.zeros(768, dtype=torch.float32)
            count = 0
            for j, tid in enumerate(tweet_ids):
                if j == 20:
                    break
                text = tweet_text[tid]
                if not text:
                    emb = torch.zeros(768, dtype=torch.float32)
                else:
                    with torch.no_grad():
                        output = feature_extract(text)
                        hidden_states = torch.tensor(output[0], dtype=torch.float32)
                        emb = hidden_states.mean(dim=0)
                user_tweet_emb += emb
                count += 1
            user_tweet_emb /= count

        user_tweet_embeddings.append(user_tweet_emb)

        if (i + 1) % checkpoint_every == 0:
            # Save checkpoint as stacked tensor. File size will grow too large if you save as list.
            torch.save(torch.stack(user_tweet_embeddings), chk_data)
            with open(chk_state, "w") as f:
                json.dump({"start_idx": i + 1}, f)
            print(f"Checkpointed at index {i+1}")

    full_tensor = torch.stack(user_tweet_embeddings, dim=0)
    torch.save(full_tensor, tensor_path)

    if os.path.exists(chk_data):
        os.remove(pathlib.Path(chk_data).resolve())
    if os.path.exists(chk_state):
        os.remove(pathlib.Path(chk_state).resolve())

    print("Finished. Saved tweets_tensor.pt")

Des_embbeding()
tweets_embedding()
