import os
import pandas as pd
import json
import ast
import re
import datetime

rootdir = 'G:/School/Grad/CS 8803 - Modern Internet Reserach/x-24-us-election'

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

    # Drop any rows where user info is missing
    df = df[df['user_id_str'].notnull()].copy()

    # Extract user features into a dict keyed by user_id_str
    users = {}

    for _, row in df.iterrows():
        user_dict = eval(row['user']) if isinstance(row['user'], str) else row['user']
        uid = user_dict.get('id_str')
        
        if uid and uid not in users:
            users[uid] = {
                "id": uid,
                "screen_name": user_dict.get("username", ""),
                "followers_count": user_dict.get("followersCount", 0),
                "friends_count": user_dict.get("friendsCount", 0),
                "statuses_count": user_dict.get("statusesCount", 0),
                "favourites_count": user_dict.get("favouritesCount", 0),
                "listed_count": user_dict.get("listedCount", 0),
                "media_count": user_dict.get("mediaCount", 0),
                "url": user_dict.get("url", ""),
                "location": user_dict.get("location", ""),
                "verified": user_dict.get("verified", False),
                "description": user_dict.get("rawDescription", ""),
                "created_at": user_dict.get("created", None)
            }

    return users

# CREATE EDGES for replies
def create_edges(df):
    # Ensure user IDs are strings for consistency
    df['in_reply_to_user_id_str'] = df['in_reply_to_user_id_str'].astype(str, errors='ignore')
    df['user_id_str'] = df['user_id_str'].astype(str, errors='ignore')

    # Only keep rows where both user and the replied-to user are present
    edge_df = df[
        df['in_reply_to_user_id_str'].notnull() &
        df['user_id_str'].notnull()
    ].copy()

    # Remove obvious placeholders like 'nan', 'None', etc.
    edge_df = edge_df[
        (edge_df['in_reply_to_user_id_str'].str.lower() != 'nan') &
        (edge_df['in_reply_to_user_id_str'].str.lower() != 'none')
    ]

    # Build edge list
    edges = pd.DataFrame({
        "source": edge_df['user_id_str'],                   # user who replied
        "target": edge_df['in_reply_to_user_id_str'],       # user being replied to
        "relation": "reply"
    })

    return edges

if __name__ == "__main__":

    all_nodes = {}
    all_edges = []
    count = 0
    for subdir, dirs, files in os.walk(rootdir):
        for file in files:
            if file.endswith("csv"):
                path = subdir + "/" + file
                
                df = pd.read_csv(filepath_or_buffer=path, low_memory=False)
                
                users= create_nodes(df)
                edges = create_edges(df)
                
                all_nodes.update(users)
                all_edges.append(edges)
                
                count += 1
                if (count % 10 == 0):
                    print("Completed " + str(count) + "/881")


    print("Saving nodes to json file")
    # Save to node.json
    with open("node.json", "w") as f:
        json.dump(list(all_nodes.values()), f, indent=2)
    print("Completed")

    print("Saving edges to csv file")  
    # Save to edge.csv
    pd.concat(all_edges, ignore_index=True).drop_duplicates(subset=['source', 'target', 'relation']).to_csv("edge.csv", index=False)
    print("Completed")

