import pandas as pd
import json
import ast
import re
import datetime

# CREATE NODES
# Match datetime.datetime(YYYY, MM, DD, HH, MM, SS, ...)
datetime_pattern = re.compile(
    r"datetime\.datetime\((\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+).*?\)"
)

def replace_datetime(match):
    y, m, d, h, mi, s = match.groups()
    # Format as ISO string (UTC)
    return f"'{'%04d-%02d-%02dT%02d:%02d:%02d+00:00' % (int(y), int(m), int(d), int(h), int(mi), int(s))}'"

def clean_user_str(s):
    if not isinstance(s, str):
        return s
    s = datetime_pattern.sub(replace_datetime, s)
    s = re.sub(r"datetime\.timezone\.[a-zA-Z_]+", "'+00:00'", s)
    return s

def parse_user_dict(s):
    try:
        return eval(clean_user_str(s))
    except Exception as e:
        print("Failed to parse:", e)
        return None

df = pd.read_csv("elections_subset.csv")  # or read_json if .jsonl
df['user'] = df['user'].apply(parse_user_dict)
df['user_id_str'] = df['user'].apply(lambda x: x.get('id_str') if isinstance(x, dict) else None)
# bad_rows = df['user'].apply(lambda x: isinstance(x, str) and not x.strip().startswith('{'))
# print(bad_rows.sum())
# print(df.loc[bad_rows, 'user'].head(3).tolist())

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
            "verified": user_dict.get("verified", False),
            "description": user_dict.get("rawDescription", ""),
            "created_at": user_dict.get("created", "")
        }

# Save to node.json
with open("node.json", "w") as f:
    json.dump(list(users.values()), f, indent=2)

# CREATE EDGES for replies

# Ensure user IDs are strings for consistency
df['in_reply_to_user_id_str'] = df['in_reply_to_user_id_str'].astype(str, errors='ignore')
df['user_id_str'] = df['user_id_str'].astype(str)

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

# Save to edge.csv
edges.to_csv("edge.csv", index=False)

