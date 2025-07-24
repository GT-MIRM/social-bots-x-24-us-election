## Using script https://github.com/LuoUndergradXJTU/TwiBot-22/blob/master/src/BotRGCN/twibot_20/preprocess_1.py
## and https://github.com/LuoUndergradXJTU/TwiBot-22/blob/master/src/BotRGCN/twibot_20/preprocess_2.py
## Removed any items that dont follow our format

import torch
import numpy as np
import pandas as pd
from decimal import Decimal
from tqdm import tqdm
from datetime import datetime as dt
from transformers import pipeline
import os
import pickle
import json
import pathlib


def create_user_and_tweet(node):
    print('processing raw data')
    
    user_rows = []
    tweet_rows = []

    for _, user in node.iterrows():
        user_id = str(user.get("id"))
        user_row = {
            "id": user_id,
            "name": user.get("name", ""),
            "username": user.get("username", ""),
            "public_metrics": user.get("public_metrics", {}),
            "url": user.get("url", ""),
            "profile_image_url": user.get("profile_image_url", ""),
            "location": user.get("location", ""),
            "verified": user.get("verified", False),
            "description": user.get("description", ""),
            "created_at": user.get("created_at", "")
        }
        user_rows.append(user_row)

        posts = user.get("posts", [])
        for post in posts:
            tweet_rows.append({
                "id": str(post.get("id")),
                "user_id": user_id,
                "content": post.get("content", ""),
                "replyCount": post.get("replyCount", 0),
                "retweetCount": post.get("retweetCount", 0),
                "likeCount": post.get("likeCount", 0),
                "quoteCount": post.get("quoteCount", 0)
            })

    user = pd.DataFrame(user_rows)
    tweet = pd.DataFrame(tweet_rows)

    return user, tweet

def create_graph_info(path):
    print('extracting graph info')
    edge_index=[]
    edge_type=[]
    for i in tqdm(range(len(edge))):
        if edge['relation'][i]=='post':
            continue
        else:
            try:
                source_id=uid_to_user_index[edge['source_id'][i]]
                target_id=uid_to_user_index[edge['target_id'][i]]
            except KeyError:
                continue
            else:
                edge_index.append([uid_to_user_index[edge['source_id'][i]],uid_to_user_index[edge['target_id'][i]]])
                edge_type.append(1)
    torch.save(torch.tensor(edge_index,dtype=torch.long).t(),path+'edge_index.pt')
    torch.save(torch.tensor(edge_type,dtype=torch.long),path+'edge_type.pt')
    edge_index = torch.load(path+'edge_index.pt')
    edge_type = torch.load(path+'edge_type.pt')

    print(edge_index.shape)
    print(edge_index)
    print(edge_type.shape)
    print(edge_type)


def create_num_properties(path):
    print('extracting num_properties')

    followers_count=[]
    for each in user['public_metrics']:
        if each is not None and each['followers_count'] is not None:
            followers_count.append(int(each['followers_count']))
        else:
            followers_count.append(0)

    friends_count=[]
    for each in user['public_metrics']:
        if each is not None and each['friends_count'] is not None:
            friends_count.append(int(each['friends_count']))
        else:
            friends_count.append(0)
          
    statuses_count=[]
    for i,each in enumerate(node['public_metrics']):
        if i==len(user):
            break
        if each is not None and isinstance(each,dict):
            if each['statuses_count'] is not None:
                statuses_count.append(each['statuses_count'])
            else:
                statuses_count.append(0)
        else:
            statuses_count.append(0)

    screen_name_length=[]
    for each in user['username']:
        if each is not None:
            screen_name_length.append(len(each))
        else:
            screen_name_length.append(int(0))
            

    created_at=user['created_at']
    created_at=pd.to_datetime(created_at,unit='s')


    df_followers_count=pd.DataFrame(followers_count)
    followers_count=(df_followers_count-df_followers_count.mean())/df_followers_count.std()
    followers_count=torch.tensor(np.array(followers_count),dtype=torch.float32)

    date0 = pd.Timestamp('2024-11-30 00:00:00', tz='UTC')
    active_days=[]
    for each in created_at:
        active_days.append((date0-each).days)
        
    active_days=pd.DataFrame(active_days)
    active_days.fillna(int(0))
    active_days=active_days.fillna(int(0)).astype(np.float32)
    active_days=(active_days-active_days.mean())/active_days.std()

    active_days=torch.tensor(np.array(active_days),dtype=torch.float32)

    screen_name_length=pd.DataFrame(screen_name_length)
    screen_name_length=(screen_name_length-screen_name_length.mean())/screen_name_length.std()
    screen_name_length=torch.tensor(np.array(screen_name_length),dtype=torch.float32)

    statuses_count=pd.DataFrame(statuses_count)
    statuses_count=(statuses_count-statuses_count.mean())/statuses_count.std()
    statuses_count=torch.tensor(np.array(statuses_count),dtype=torch.float32)

    friends_count=pd.DataFrame(friends_count)
    friends_count=(friends_count-friends_count.mean())/friends_count.std()
    friends_count=torch.tensor(np.array(friends_count),dtype=torch.float32)

    num_properties_tensor=torch.cat([followers_count,active_days,screen_name_length, friends_count, statuses_count], dim=1)
    torch.save(num_properties_tensor,path+'num_properties_tensor.pt')

def create_cat_properties(path):
    print('extracting cat_properties')
    default_profile_image=[]
    for each in user['profile_image_url']:
        if each is not None:
            if each=='https://abs.twimg.com/sticky/default_profile_images/default_profile_normal.png':
                default_profile_image.append(int(1))
            else:
                default_profile_image.append(int(0))
        else:
            default_profile_image.append(int(1))

    default_profile_image_tensor=torch.tensor(default_profile_image,dtype=torch.float)

    if 'protected' not in user.columns:
        user['protected'] = False

    protected=user['protected']
    protected_list=[]
    for each in protected:
        if each == 'True ' or each is True:
            protected_list.append(1)
        else:
            protected_list.append(0)

    verified=user['verified']
    verified_list=[]
    for each in verified:
        if each == 'True ' or each is True:
            verified_list.append(1)
        else:
            verified_list.append(0)

    cat_properties_tensor = torch.stack([default_profile_image_tensor,
                                         torch.tensor(protected_list, dtype=torch.float),
                                         torch.tensor(verified_list, dtype=torch.float)], dim=1)
    torch.save(cat_properties_tensor, path + 'cat_properties_tensor.pt')


def get_each_user_tweets(edge, results_path):
    edge=edge[edge.relation=='post']

    src = list(edge[edge["relation"] == 'post']["source_id"])
    dst = list(edge[edge["relation"] == 'post']["target_id"])

    new_src = []
    new_dst = []
                
    for s, t in tqdm(zip(src, dst)):
        new_src.append(s)
        new_dst.append(t)
                    
    src = new_src
    dst = new_dst
                
    src = [x for x in src if pd.notna(x) and x in uid_to_user_index]
    src = list(map(lambda x: uid_to_user_index[x], src))
    
    dst = [x for x in dst if pd.notna(x) and x in tid_to_tweet_index]
    dst = list(map(lambda x: tid_to_tweet_index[x], dst))

    # Keep only edges where both source and target IDs exist in their respective dictionaries
    edge = edge[
        edge['target_id'].isin(tid_to_tweet_index) &
        edge['source_id'].isin(uid_to_user_index)
    ].copy()

    edge['target_id'] = edge['target_id'].map(tid_to_tweet_index)
    edge['source_id'] = edge['source_id'].map(uid_to_user_index)


    dict={i:[] for i in range(len(user))}
    for i in tqdm(range(len(edge))):
        try:
            edge.iloc[i]['source_id']
        except KeyError:
            continue
        else:
            dict[edge.iloc[i]['source_id']].append(edge.iloc[i]['target_id'])

    results_path = os.path.join(results_path, "each_user_tweets.npy")
    np.save(results_path, dict)

def Des_embbeding(path):
        print('Running des_embedding...')

        tensor_path = os.path.join(path, "des_tensor.pt")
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

        des_tensor = torch.stack(des_embeds, dim=0)
        torch.save(des_tensor, tensor_path)
        print('Completed des_embedding. Saved des_tensor.pt')

def tweets_embedding(path, resume=True, checkpoint_every=20000):
    """
    Incrementally builds tweets_tensor.pt.
    Parameters:
    - path: Directory to save the tensor and state files.
    - resume: If True, resumes from the last checkpoint.
    - checkpoint_every: Saves progress every N users.
    """
    chk_data = os.path.join(path, "tweets_partial.pt")
    chk_state = os.path.join(path, "tweets_state.json")

    print("tweets_embedding...")
    tensor_path = os.path.join(path, "tweets_tensor.pt")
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

def sci_to_str(x):
    """ Convert scientific notation strings to string representation of integers. """
    if pd.isna(x):
        return None
    # Parse the "e+18" string
    return str(int(Decimal(x)))

if __name__ == "__main__":
    results_path = 'results/'
    edge_path = 'processed_data/edge.csv'
    node_path = 'processed_data/node.json'

    print('loading raw data')
    node=pd.read_json(node_path)
    edge=pd.read_csv(edge_path, dtype={'source_id': str, 'target_id': str})
    edge["source_id"] = edge["source_id"].apply(sci_to_str)
    edge["target_id"] = edge["target_id"].apply(sci_to_str)

    user, tweet = create_user_and_tweet(node)

    user_index_to_uid = user['id'].astype(str).apply(sci_to_str).tolist()
    tweet_index_to_tid = tweet['id'].astype(str).apply(sci_to_str).tolist()
    uid_to_user_index: dict[str, int] = {x : i for i, x in enumerate(user_index_to_uid)}
    tid_to_tweet_index: dict[str, int] =  {x : i for i, x in enumerate(tweet_index_to_tid)}

    if not os.path.exists("results"):
        os.mkdir("results")

    # Save
    path = os.path.join(results_path, "uid_to_user_index.pkl")
    with open(path, 'wb') as f:
        pickle.dump(uid_to_user_index, f)

    create_graph_info(results_path)
    create_num_properties(results_path)
    create_cat_properties(results_path)
    get_each_user_tweets(edge, results_path)

    user_text=list(user['description'])
    tweet_text = [text for text in tweet.content]
    path = os.path.join(results_path, "each_user_tweets.npy")
    each_user_tweets = np.load(path, allow_pickle=True).item()

    # if you do not have a CUDA approved GPU, use device=-1 to use your CPU
    device_id = 0 if torch.cuda.is_available() else -1
    feature_extract=pipeline('feature-extraction',model='roberta-base',tokenizer='roberta-base',device=device_id,padding=True, truncation=True,max_length=50, add_special_tokens = True)

    Des_embbeding(results_path)
    tweets_embedding(results_path)