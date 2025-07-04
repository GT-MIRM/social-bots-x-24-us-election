## Using script https://github.com/LuoUndergradXJTU/TwiBot-22/blob/master/src/BotRGCN/twibot_20/preprocess_1.py
## and https://github.com/LuoUndergradXJTU/TwiBot-22/blob/master/src/BotRGCN/twibot_20/preprocess_2.py
## Removed any items that dont follow our format

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime as dt
from transformers import pipeline
import os
import pickle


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

    edge = edge[edge['target_id'].isin(tid_to_tweet_index)].copy()
    edge['target_id'] = edge['target_id'].map(tid_to_tweet_index)
    edge['source_id']=list(map(lambda x:uid_to_user_index[x],edge['source_id'].values))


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
        print('Running feature1 embedding')
        path = os.path.join(path, "des_tensor.pt")
        if not os.path.exists(path):
            des_vec=[]
            for k,each in enumerate(tqdm(user_text)):
                if each is None:
                    des_vec.append(torch.zeros(768))
                else:
                    feature=torch.Tensor(feature_extract(each))
                    for (i,tensor) in enumerate(feature[0]):
                        if i==0:
                            feature_tensor=tensor
                        else:
                            feature_tensor+=tensor
                    feature_tensor/=feature.shape[1]
                    des_vec.append(feature_tensor)
                    
            des_tensor=torch.stack(des_vec,0)
            torch.save(des_tensor,path)
        else:
            des_tensor=torch.load(path)
        print('Finished')
        return des_tensor

def tweets_embedding(path):
        print('Running feature2 embedding')
        path = os.path.join(path, "tweets_tensor.pt")
        if not os.path.exists(path):
            tweets_list=[]
            for i in tqdm(range(len(each_user_tweets))):
                if len(each_user_tweets[i])==0:
                    total_each_person_tweets=torch.zeros(768)
                else:
                    for j in range(len(each_user_tweets[i])):
                        each_tweet=tweet_text[each_user_tweets[i][j]]
                        if each_tweet is None:
                            total_word_tensor=torch.zeros(768)
                        else:
                            each_tweet_tensor=torch.tensor(feature_extract(each_tweet))
                            for k,each_word_tensor in enumerate(each_tweet_tensor[0]):
                                if k==0:
                                    total_word_tensor=each_word_tensor
                                else:
                                    total_word_tensor+=each_word_tensor
                            total_word_tensor/=each_tweet_tensor.shape[1]
                        if j==0:
                            total_each_person_tweets=total_word_tensor
                        elif j==20:
                            break
                        else:
                            total_each_person_tweets+=total_word_tensor
                    if (j==20):
                        total_each_person_tweets/=20
                    else:
                        total_each_person_tweets/=len(each_user_tweets[i])
                        
                tweets_list.append(total_each_person_tweets)
                        
            tweet_tensor=torch.stack(tweets_list)
            torch.save(tweet_tensor, path)
            
        else:
            tweets_tensor=torch.load(path)
        print('Finished')

# AI generated improvement of tweets_embedding
# def tweets_embedding(path):
#     print('Running feature2 embedding')
#     save_path = os.path.join(path, "tweets_tensor.pt")
#     if os.path.exists(save_path):
#         print('Finished')
#         return torch.load(save_path)

#     print("Prepare mapping: user_id -> list of tweet indices (limit 20 per user)")
#     user_ids = list(each_user_tweets.keys())
#     user_tweet_indices = [
#         [tid_to_tweet_index[str(tid)] for tid in each_user_tweets[uid][:20] if str(tid) in tid_to_tweet_index]
#         for uid in user_ids
#     ]

#     print("Flatten all tweet indices and keep mapping to user")
#     tweet_indices = []
#     user_ptrs = []
#     for i, tweet_list in enumerate(user_tweet_indices):
#         tweet_indices.extend(tweet_list)
#         user_ptrs.extend([i] * len(tweet_list))

#     print("Get tweet texts")
#     all_tweet_texts = [tweet_text[idx] if tweet_text[idx] is not None else "" for idx in tweet_indices]

#     print("Batch process all tweets")
#     batch_size = 64
#     tweet_embeds = []
#     for i in tqdm(range(0, len(all_tweet_texts), batch_size)):
#         batch = all_tweet_texts[i:i+batch_size]
#         features = feature_extract(batch)
#         # Average over sequence length for each tweet
#         for feat in features:
#             tweet_embeds.append(torch.tensor(feat).mean(dim=0))

#     print("Aggregate per user")
#     user_embeds = [torch.zeros(768) for _ in range(len(user_ids))]
#     user_counts = [0 for _ in range(len(user_ids))]
#     for idx, user_idx in enumerate(user_ptrs):
#         user_embeds[user_idx] += tweet_embeds[idx]
#         user_counts[user_idx] += 1

#     print("Final averaging")
#     for i in range(len(user_embeds)):
#         if user_counts[i] > 0:
#             user_embeds[i] /= user_counts[i]
#         else:
#             user_embeds[i] = torch.zeros(768)

#     tweet_tensor = torch.stack(user_embeds)
#     torch.save(tweet_tensor, save_path)
#     print('Finished')
#     return tweet_tensor

if __name__ == "__main__":
    results_path = 'results/'
    edge_path = 'processed data/edge.csv'
    node_path = 'processed data/node.json'

    print('loading raw data')
    node=pd.read_json(node_path)
    edge=pd.read_csv(edge_path, dtype={'source_id': str, 'target_id': str})
    edge['source_id'] = edge['source_id'].astype(dtype=float)
    edge['target_id'] = edge['target_id'].astype(float)

    user, tweet = create_user_and_tweet(node)

    user_index_to_uid = list(user.id.astype(float))
    tweet_index_to_tid = list(tweet.id.astype(float))
    uid_to_user_index: dict[float, int] = {x : i for i, x in enumerate(user_index_to_uid)}
    tid_to_tweet_index: dict[float, int] =  {x : i for i, x in enumerate(tweet_index_to_tid)}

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