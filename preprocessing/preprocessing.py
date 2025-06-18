import os
import pandas as pd
import json
import ast
import re
import datetime

rootdir = 'G:/School/Grad/CS 8803 - Modern Internet Reserach/x-24-us-election'
all_nodes = {}
all_edges = []

# CREATE NODES
# Match datetime.datetime(YYYY, MM, DD, HH, MM, SS, ...)
datetime_pattern = re.compile(
    r"datetime\.datetime\((\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)(?:,\s*(\d+))?(?:,[^)]+)?\)"
)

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
    try:
        return eval(clean_user_str(s))
    except Exception as e:
        print(f"Failed to parse: {e}\nID: {s}\n")
        return None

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
        uid = user_dict.get('id_str')
        
        if uid:
            tweet = {
                "id": row.get('id_str', ""),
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
                    "public_metrics": {
                        "followers_count": user_dict.get("followersCount", 0),
                        "friends_count": user_dict.get("friendsCount", 0),
                        "statuses_count": user_dict.get("statusesCount", 0),
                        "favourites_count": user_dict.get("favouritesCount", 0),
                        "listed_count": user_dict.get("listedCount", 0),
                        "media_count": user_dict.get("mediaCount", 0),
                    },
                    "url": user_dict.get("url", ""),
                    "profile_image_url": user_dict.get("profileImageUrl", ""),
                    "location": user_dict.get("location", ""),
                    "verified": user_dict.get("verified", False),
                    "description": user_dict.get("rawDescription", ""),
                    "created_at": user_dict.get("created", None),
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

        # Remove obvious placeholders like 'nan', 'None', etc.
        reply_edges = df[
            (df[reply_col].str.lower() != 'nan') &
            (df[reply_col].str.lower() != 'none') &
            (df[reply_col].str.lower() != 'pw')
        ]

        # Build edge list
        reply_edge_list = pd.DataFrame({
            "source_id": reply_edges['user_id_str'],  # user who replied
            "relation": "reply",
            "target_id": reply_edges[reply_col]  # user being replied to
        })
        edges = pd.concat([edges, reply_edge_list], ignore_index=True)
    
    if 'retweetedTweet' in df.columns:
        retweet_edges = df[(df['retweetedTweet'] == True)].copy()

        # Build edge list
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
    
    # Build edge list
    post_edge_list = pd.DataFrame({
        "source_id": post_edges['user_id_str'],  # user who replied
        "relation": "post",
        "target_id": post_edges['id_str']  # id of tweet
    })
    edges = pd.concat([edges, post_edge_list], ignore_index=True)

    return edges

if __name__ == "__main__":
    count = 0
    for subdir, dirs, files in os.walk(rootdir):
        for file in files:
            if file.endswith("csv"):
                path = os.path.join(subdir, file)
                print(path)
                
                df = pd.read_csv(filepath_or_buffer=path, low_memory=False)
                
                create_nodes(df)
                
                edges = create_edges(df)
                all_edges.extend(edges)

                count += 1
                if (count % 10 == 0):
                    pd.concat(all_edges, ignore_index=True).drop_duplicates(subset=['source', 'target', 'relation']).to_csv("edge.csv", mode='a', index=False, header=(count == 10))
                    all_edges = []
                    print("Completed " + str(count) + "/881")


    print("Saving nodes to json file")
    # Save to node.json
    with open("node.json", "w") as f:
        json.dump(list(all_nodes.values()), f, indent=2)
    print("Completed")

