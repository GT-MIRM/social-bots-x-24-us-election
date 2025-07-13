import pandas as pd
import networkx as nx
from collections import Counter
from tqdm import tqdm
import json
import csv
import matplotlib.pyplot as plt
import graphistry

key_id = ""
secret_key = ""

def setup_graph():
    print("Loading labels...")
    df_labels = pd.read_csv("labels.csv")
    df_labels["label"] = df_labels["prediction"].map({0: "human", 1: "bot"})
    print(f"Labels loaded: {len(df_labels)} rows")

    label_counts = df_labels["label"].value_counts()
    print(f"Number of humans: {label_counts.get('human', 0)}")
    print(f"Number of bots: {label_counts.get('bot', 0)}")
    print(f"Percentage of bots in labels: {label_counts.get('bot', 0) / label_counts.sum() * 100:.2f}%")

    print("Loading edges...")
    df_edges = pd.read_csv("edge.csv")
    print(f"Edges loaded: {len(df_edges)} rows")

    print("Building graph...")
    G = nx.from_pandas_edgelist(df_edges, source="source_id", target="target_id", create_using=nx.DiGraph())
    print(f"Total nodes: {G.number_of_nodes()}")
    print(f"Total edges: {G.number_of_edges()}")

    print("Assigning labels to graph nodes...")
    label_dict = df_labels.set_index("user_id")["label"].to_dict()
    nx.set_node_attributes(G, label_dict, name="label")

    return G

def calculate_page_rank(G):
    print("Calculating PageRank...")
    pagerank = nx.pagerank(G)
    nx.set_node_attributes(G, pagerank, name="pagerank")
    print("PageRank calculation complete.")

    bots = [n for n in G.nodes if G.nodes[n].get("label") == "bot"]
    print(f"Total bots: {len(bots)}")
    top_bots = sorted(bots, key=lambda n: G.nodes[n].get("pagerank", 0), reverse=True)[:100]

    print("Finding bot to human interactions...")
    bot_targets = []
    bot_human_edges = []
    for source, target in tqdm(G.edges(), desc="Processing edges"):
        if G.nodes[source].get("label") == "bot" and G.nodes[target].get("label") == "human":
            bot_targets.append(target)
            bot_human_edges.append((source, target))

    source_counts = Counter([source for source, _ in bot_human_edges])
    average_targets_per_bot = sum(source_counts.values()) / len(source_counts)
    print(f"Average number of human targets per bot: {average_targets_per_bot:.2f}")

    filtered_bot_edges = [
        (source, target)
        for source, target in bot_human_edges
        if source_counts[source] > 5
    ]

    create_graphistry_graph(filtered_bot_edges)

    csv_filename = "bot_to_human_interactions_multiple.csv"
    with open(csv_filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "target"])
        writer.writerows(filtered_bot_edges)

    print(f"Saved {len(filtered_bot_edges)} bot→human edges to {csv_filename}")

    target_counts = Counter(bot_targets)
    most_targeted_humans = target_counts.most_common(10)
    print(f"Most targeted humans: {most_targeted_humans}")

    print("Calculating average PageRank for bots and humans...")
    bot_pageranks = [pagerank[n] for n in bots]
    humans = [n for n in G.nodes if G.nodes[n].get("label") == "human"]
    print(f"Total humans: {len(humans)}")
    human_pageranks = [pagerank[n] for n in humans]

    avg_bot = sum(bot_pageranks) / len(bot_pageranks) if bot_pageranks else 0
    print(f"Average bot PageRank: {avg_bot}")

    avg_human = sum(human_pageranks) / len(human_pageranks) if human_pageranks else 0
    print(f"Average human PageRank: {avg_human}")

    results = {
        "num_bots": len(bots),
        "num_humans": len(humans),
        "top_bots": top_bots,
        "most_targeted_humans": most_targeted_humans,
        "avg_bot_pagerank": avg_bot,
        "avg_human_pagerank": avg_human
    }
    return results

def create_graphistry_graph(filtered_bot_edges): 
    df_edges = pd.DataFrame(filtered_bot_edges, columns=['source', 'target'])

    nodes = set(df_edges['source']) | set(df_edges['target'])
    bot_nodes = set(df_edges['source'])

    node_labels = []
    for node in nodes:
        if node in bot_nodes:
            label = 'bot'
            color = '#FF0000'
        else:
            label = 'human'
            color = "#0617FF"
        node_labels.append({'node_id': node, 'label': label, 'color': color})

    df_nodes = pd.DataFrame(node_labels)

    graphistry.register(api=3, protocol="https", server="hub.graphistry.com", personal_key_id=key_id, personal_key_secret=secret_key)
    graphistry.bind(
        source='source',
        destination='target',
        node='node_id',
        point_color='color',
    ).nodes(df_nodes).edges(df_edges).plot()

if __name__ == "__main__":
    
    G = setup_graph()
    results = calculate_page_rank(G)

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Results saved to results.json")