import os
import pandas as pd
import json
import re
import datetime
import ast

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

def safe_parse(data):
    """
    Parse the column that looks like a list/dict.
    If it fails, return an empty list.
    """
    if pd.isna(data) or data in ("", "[]"):
        return []

    # If it looks like a JSON string, try parsing it as JSON
    try:
        return json.loads(data)
    except (json.JSONDecodeError, TypeError):
        pass

    # Otherwise try to evaluate it as a Python literal
    try:
        return ast.literal_eval(data)
    except Exception:
        # If it fails, return an empty list
        return []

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
                "quoteCount": row.get('quoteCount', 0),
                "viewCount": safe_parse(row.get("viewCount")),
                "lang": row.get("lang", ""),
                "url": row.get("url", ""),
                "epoch": float(row.get("epoch", 0)),
                "date": row.get("date", ""),
                "type": row.get("type", ""),
                "hashtags": safe_parse(row.get("hashtags")),
                "mentionedUsers": safe_parse(row.get("mentionedUsers")),
                "links": safe_parse(row.get("links")),
                "media": safe_parse(row.get("media")),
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
                    },
                    "url": user_dict.get("url", ""),
                    "profile_image_url": user_dict.get("profileImageUrl", ""),
                    "location": user_dict.get("location", ""),
                    "verified": user_dict.get("verified", False),
                    "protected": user_dict.get("protected", False),
                    "description": user_dict.get("rawDescription", ""),
                    "created_at": user_dict.get("created", None),
                    "posts": [tweet],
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
    rootdir = 'data/x-24-us-election'
    node_save_path = "node.json"
    edge_save_path = "edge.csv"

    # Count the number of CSV files we will process
    total_csv = sum(1 for subdir, dirs, files in os.walk(rootdir) for file in files if file.lower().endswith(".csv"))
    print(f"Processing {total_csv} CSV files...")

    count = 0
    for subdir, dirs, files in os.walk(rootdir):
        for file in files:
            if file.endswith("csv"):
                path = os.path.join(subdir, file)
                print(path)

                df = pd.read_csv(filepath_or_buffer=path, low_memory=False)
                create_nodes(df)
                edges = create_edges(df)
                all_edges.append(edges)

                count += 1
                if (count % 10 == 0): # save every 10 files
                    pd.concat(all_edges, ignore_index=True).drop_duplicates(subset=['source_id', 'relation', 'target_id']).to_csv(edge_save_path, mode='a', index=False, header=(count == 10))
                    all_edges = []
                    print(f"Completed {count}/{total_csv}")

    if all_edges: # if there are any remaining edges to save
        pd.concat(all_edges, ignore_index=True).drop_duplicates(subset=['source_id','relation','target_id']).to_csv(edge_save_path, mode='a', index=False, header=False)
        print(f"Added remaining {len(all_edges)} edge(s)")
    print(f"Saved edges to {edge_save_path}")

    print("Saving nodes to json file")
    # Save to node.json
    with open(node_save_path, 'w') as f:
        json.dump(list(all_nodes.values()), f, indent=2)
    print("Completed")

