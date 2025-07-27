import os
import pandas as pd
import json
import re
import datetime
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import ast
from decimal import Decimal
all_nodes = {}
all_edges = []

# CREATE NODES
# Match datetime.datetime(YYYY, MM, DD, HH, MM, SS, ...)
datetime_pattern = re.compile(
    r"datetime\.datetime\((\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)(?:,\s*(\d+))?(?:,[^)]+)?\)"
)

def sci_to_str(x):
    try:
        return str(int(Decimal(str(x))))
    except Exception:
        return str(x)  # fallback
    
def replace_datetime(match):
    y, m, d, h, mi, s = match.groups()
    s = s or 0
    # Format as ISO string (UTC)
    dt = datetime.datetime(int(y), int(m), int(d), int(h), int(mi), int(s), tzinfo=datetime.timezone.utc)
    return f"'{dt.isoformat()}'"

def clean_user_str(s):
    if not isinstance(s, str):
        return s
    s = datetime_pattern.sub(replace_datetime, s)
    return s

def parse_user_dict(s):
    if not isinstance(s, str):
        return None
    try:
        return ast.literal_eval(clean_user_str(s))
    except Exception as e:
        print(f"Failed to parse: {e}\nID: {s}\n")
        return None

def sci_to_str(x):
    if pd.isna(x):
        return None
    # Decimal will parse the "e+18" string exactly
    # x:"1.823707644424807e+18" → Decimal:"1823707644424807000" → str:"1823707644424807000"
    return str(int(Decimal(x)))

def create_nodes(df):
    df['user'] = df['user'].apply(parse_user_dict)
    df['user_id_str'] = df['user'].apply(lambda x: x.get('id_str') if isinstance(x, dict) else None)

    for col in ['replyCount', 'retweetCount', 'likeCount', 'quoteCount']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)


    # Drop any rows where user info is missing
    df = df[df['user_id_str'].notnull()].copy()

    for _, row in df.iterrows():
        user_dict = row['user']
        uid = sci_to_str(user_dict.get('id_str'))
        
        if uid:
            tweet = {
                "id": sci_to_str(row.get('id_str', "")),
                "content": row.get('rawContent', ""),
                "replyCount": row.get('replyCount', 0),
                "retweetCount": row.get('retweetCount', 0),
                "likeCount": row.get('likeCount', 0),
                "quoteCount": row.get('quoteCount', 0)
            }
            if uid not in all_nodes:
                all_nodes[uid] = {
                    "id": uid,
                    "name": user_dict.get("username", ""),
                    "username": row.get("username", ""),
                    # "public_metrics": {
                    #     "followers_count": user_dict.get("followersCount", 0),
                    #     "friends_count": user_dict.get("friendsCount", 0),
                    #     "statuses_count": user_dict.get("statusesCount", 0),
                    # },
                    "url": user_dict.get("url", ""),
                    # "profile_image_url": user_dict.get("profileImageUrl", ""),
                    # "location": user_dict.get("location", ""),
                    # "verified": user_dict.get("verified", False),
                    # "protected": user_dict.get("protected", False),
                    # "description": user_dict.get("rawDescription", ""),
                    # "created_at": user_dict.get("created", None),
                    "posts": [tweet]
                }
            else:
                all_nodes[uid]["posts"].append(tweet)

# CREATE EDGES for replies
def create_edges(df):
    # Ensure user IDs are strings for consistency
    df['user_id_str'] = df['user_id_str'].astype(str, errors='ignore')
    
    # Only keep rows where user is present
    df = df[df['user_id_str'].notnull()].copy()

    edges = pd.DataFrame(columns=["source_id", "relation", "target_id"])

    # collect replies
    reply_col = ""
    if 'in_reply_to_user_id_str' in df.columns:
        reply_col = "in_reply_to_user_id_str"
    elif 'inReplyToUser' in df.columns:
        reply_col = "inReplyToUser"

    if reply_col:
        df[reply_col] = df[reply_col].astype(str, errors='ignore')

        reply_edges = df[
            (df[reply_col].str.lower() != 'nan') &
            (df[reply_col].str.lower() != 'none') &
            (df[reply_col].str.lower() != 'pw')
        ]
        reply_edge_list = pd.DataFrame({
            "source_id": reply_edges['user_id_str'],  # user who replied
            "relation": "reply",
            "target_id": reply_edges[reply_col]  # user being replied to
        })
        edges = pd.concat([edges, reply_edge_list], ignore_index=True)
    
    if 'retweetedTweet' in df.columns:
        retweet_edges = df[(df['retweetedTweet'] == True)].copy()
        retweet_edge_list = pd.DataFrame({
            "source_id": retweet_edges['user_id_str'],  # user who replied
            "relation": "retweet",
            "target_id": retweet_edges['id_str']  # id of tweet
        })
        edges = pd.concat([edges, retweet_edge_list], ignore_index=True)
    
    # posts
    post_edges = df[
        (df['retweetedTweet'] == False) &
        ((df[reply_col].str.lower() == 'nan') |
        (df[reply_col].str.lower() == 'none') |
        (df[reply_col].str.lower() == 'pw'))
        ].copy()
    
    post_edge_list = pd.DataFrame({
        "source_id": post_edges['user_id_str'],  # user who replied
        "relation": "post",
        "target_id": post_edges['id_str']  # id of tweet
    })
    edges = pd.concat([edges, post_edge_list], ignore_index=True)

    return edges

if __name__ == "__main__":
    ''' Processes x-24-us-election CSV files to create nodes and edges used to generate BotMoE-compatble PyTorch tensors. '''
    rootdir = '/home/hice1/yabdelhafeez3/scratch/x-24-us-election'
    # node_save_path = "/home/hice1/yabdelhafeez3/scratch/node.json"
    node_save_path = f"{rootdir}/node_updated.parquet"
    edge_save_path = f"{rootdir}/edge.csv"

    # Count the number of CSV files we will process
    total_csv = sum(1 for subdir, dirs, files in os.walk(rootdir) for file in files if file.lower().endswith(".csv.gz"))
    print(f"Processing {total_csv} CSV files...")
    all_files = [
        os.path.join(subdir, file)
        for subdir, dirs, files in os.walk(rootdir)
        for file in files
        if file.endswith(".csv.gz")
    ]
    # # TODO: remove later
    # all_files = all_files[-2:]

    print(f"Processing {len(all_files)} CSV files...")
    count = 0
    for path in tqdm(all_files, desc="Processing CSV files"):
        df = pd.read_csv(filepath_or_buffer=path, low_memory=False)
        create_nodes(df)
        # edges = create_edges(df)
        # all_edges.append(edges)

        count += 1
        # if (count % 10 == 0): # save every 10 files
        #     pd.concat(all_edges, ignore_index=True).drop_duplicates(subset=['source_id', 'relation', 'target_id']).to_csv(edge_save_path, mode='a', index=False, header=(count == 10))
        #     all_edges = []
        #     print(f"Completed {count}/{total_csv}")

    # if all_edges: # if there are any remaining edges to save
    #     pd.concat(all_edges, ignore_index=True).drop_duplicates(subset=['source_id','relation','target_id']).to_csv(edge_save_path, mode='a', index=False, header=False)
    #     print(f"Added remaining {len(all_edges)} edge(s)")
    # print(f"Saved edges to {edge_save_path}")

    # print("Saving nodes to json file")
    # # Save to node.json
    # with open(node_save_path, 'w') as f:
    #     json.dump(list(all_nodes.values()), f, indent=2)
    print("saving nodes to parquet file")
    node_df = pd.DataFrame(all_nodes.values())
    node_df.to_parquet(node_save_path, index=False)
    # print("Completed")

