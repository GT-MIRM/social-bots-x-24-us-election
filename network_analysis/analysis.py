import pandas as pd
import networkx as nx
from collections import Counter
from tqdm import tqdm
import json
import csv
import graphistry
import os
from dotenv import load_dotenv


load_dotenv()
key_id = os.getenv("KEY_ID")
secret_key = os.getenv("SECRET_KEY")

results = {}

def setup_graph():
    print("---- Graph Setup ----")
    
    df_labels = pd.read_csv("ensemble_predictions.csv")
    df_labels["label"] = df_labels["prediction"].map({0: "human", 1: "bot"})
    df_labels['user_id'] = pd.to_numeric(df_labels['user_id'], errors='coerce')
    df_labels.dropna(subset=['user_id'], inplace=True)
    df_labels['user_id'] = df_labels['user_id'].apply(lambda x: str(int(x)))
    print(f"Labels loaded: {len(df_labels)} rows")
    print("Unique user_ids in labels:", df_labels["user_id"].nunique())
    print("Any NaNs in user_id?", df_labels["user_id"].isnull().any())

    label_counts = df_labels["label"].value_counts()
    bot_counts = label_counts.get('bot', 0)
    percentage_of_bots = bot_counts / label_counts.sum() * 100.0
    print(f"\nNumber of humans: {label_counts.get('human', 0)}")
    print(f"Number of bots: {bot_counts}")
    print(f"Percentage of bots in labels: {percentage_of_bots}%")
    results["percentage_of_bots"] = percentage_of_bots

    df_edges = pd.read_csv("filtered_edges.csv")
    df_edges.dropna(subset=["source_id", "target_id"], inplace=True)
    df_edges['source_id'] = df_edges['source_id'].apply(lambda x: str(int(x)))
    df_edges['target_id'] = df_edges['target_id'].apply(lambda x: str(int(x)))
    print(f"Edges loaded: {len(df_edges)} rows")

    label_ids = set(df_labels["user_id"])
    edge_ids = set(df_edges["source_id"]).union(set(df_edges["target_id"]))
    intersection = label_ids & edge_ids

    print(f"\nLabel ID count: {len(label_ids)}")
    print(f"Edge ID count: {len(edge_ids)}")
    print(f"Matching IDs in both: {len(intersection)}")

    print("Building graph...")
    G = nx.from_pandas_edgelist(df_edges, source="source_id", target="target_id", create_using=nx.DiGraph())
    print(f"Total nodes: {G.number_of_nodes()}")
    print(f"Total edges: {G.number_of_edges()}")

    print("Assigning labels to graph nodes...")
    label_dict = df_labels.set_index("user_id")["label"].to_dict()
    nx.set_node_attributes(G, label_dict, name="label")

    return G

def get_human_nodes():
    humans = [n for n in G.nodes if G.nodes[n].get("label") == "human"]
    print(f"Total humans found in edge list: {len(humans)}")
    results["num_humans"] = len(humans)
    return humans

def get_bot_nodes():
    bots = [n for n in G.nodes if G.nodes[n].get("label") == "bot"]
    print(f"Total bots found in edge list: {len(bots)}")
    results["num_bots"] = len(bots)
    return bots

def calculate_pagerank():
    print("\n---- PageRank Calculations ----")

    pagerank = nx.pagerank(G)
    nx.set_node_attributes(G, pagerank, name="pagerank")
    print("PageRank calculation complete.")

    top_bots = sorted(bots, key=lambda n: G.nodes[n].get("pagerank", 0), reverse=True)[:10000]
    results["top_bots"] = top_bots[:10]
    top_bots_set = set(top_bots) 
    edges_for_top_bots = [(u, v) for u, v in G.edges() if u in top_bots_set]
    create_graphistry_graph(edges_for_top_bots)

    print("Calculating average PageRank for bots and humans...")
    bot_pageranks = [pagerank[n] for n in bots]
    human_pageranks = [pagerank[n] for n in humans]

    avg_bot = sum(bot_pageranks) / len(bot_pageranks)
    avg_human = sum(human_pageranks) / len(human_pageranks)
    diff_page_rank = (abs(avg_bot - avg_human) / avg_human) * 100.0
    
    print(f"Average bot: {avg_bot}")
    print(f"Average human: {avg_human}")
    print(f"Difference: {diff_page_rank}")

    results["avg_bot_pagerank"] = avg_bot
    results["avg_human_pagerank"] = avg_human
    results["diff_between_pagerank"] = diff_page_rank

def bot_analysis():
    print("\n---- Bot Analysis ----")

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
    results["most_targeted_humans"] = most_targeted_humans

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

def degree_centrality_analysis():
    print("\n---- Degree Centrality Analysis ----")

    degree = nx.degree_centrality(G)
    in_degree = nx.in_degree_centrality(G)
    out_degree = nx.out_degree_centrality(G)

    bot_degree = [degree[n] for n in bots if n in degree]
    human_degree = [degree[n] for n in humans if n in degree]

    bot_in_degree = [in_degree[n] for n in bots if n in in_degree]
    human_in_degree = [in_degree[n] for n in humans if n in in_degree]

    bot_out_degree = [out_degree[n] for n in bots if n in out_degree]
    human_out_degree = [out_degree[n] for n in humans if n in out_degree]

    avg_bot_deg = sum(bot_degree) / len(bot_degree)
    avg_human_deg = sum(human_degree) / len(human_degree)
    diff_between_deg = (abs(avg_bot_deg - avg_human_deg) / avg_human_deg) * 100.0

    avg_bot_in = sum(bot_in_degree) / len(bot_in_degree)
    avg_human_in = sum(human_in_degree) / len(human_in_degree)
    diff_between_in = (abs(avg_bot_in - avg_human_in) / avg_human_in) * 100.0

    avg_bot_out = sum(bot_out_degree) / len(bot_out_degree)
    avg_human_out = sum(human_out_degree) / len(human_out_degree)
    diff_between_out = (abs(avg_bot_out - avg_human_out) / avg_human_out) * 100.0

    print(f"Avg bot total degree: {avg_bot_deg}")
    print(f"Avg human total degree: {avg_human_deg}")
    print(f"Difference between total degree: {diff_between_deg}")

    print(f"\nAvg bot in degree: {avg_bot_in}")
    print(f"Avg human in degree: {avg_human_in}")
    print(f"Difference between in degree: {diff_between_in}")

    print(f"\nAvg bot out degree: {avg_bot_out}")
    print(f"Avg human out degree: {avg_human_out}")
    print(f"Difference between out degree: {diff_between_out}")

    results["avg_bot_degree_centrality"] = avg_bot_deg
    results["avg_human_degree_centrality"] = avg_human_deg
    results["diff_between_degree_centrality"] = diff_between_deg

    results["avg_bot_in_degree_centrality"] = avg_bot_in
    results["avg_human_in_degree_centrality"] = avg_human_in
    results["diff_between_in_degree_centrality"] = diff_between_in

    results["avg_bot_out_degree_centrality"] = avg_bot_out
    results["avg_human_out_degree_centrality"] = avg_human_out
    results["diff_between_out_degree_centrality"] = diff_between_out


def advanced_centrality_analysis():
    print("\n---- Advanced Centrality Analysis ----")

    try:
        eigen = nx.eigenvector_centrality(G, max_iter=1000)
    except nx.NetworkXException as e:
        print("Eigenvector centrality failed:", e)
        eigen = {}

    try:
        katz = nx.katz_centrality(G, alpha=0.005, beta=1.0, max_iter=1000)
    except nx.NetworkXException as e:
        print("Katz centrality failed:", e)
        katz = {}

    bot_eigen = [eigen[n] for n in bots if n in eigen]
    human_eigen = [eigen[n] for n in humans if n in eigen]

    bot_katz = [katz[n] for n in bots if n in katz]
    human_katz = [katz[n] for n in humans if n in katz]

    avg_bot_eigen = sum(bot_eigen) / len(bot_eigen)
    avg_human_eigen = sum(human_eigen) / len(human_eigen)
    diff_between_eigen = (abs(avg_bot_eigen - avg_human_eigen) / avg_human_eigen) * 100.0

    avg_bot_katz = sum(bot_katz) / len(bot_katz)
    avg_human_katz = sum(human_katz) / len(human_katz)
    diff_between_katz = (abs(avg_bot_katz - avg_human_katz) / avg_human_katz) * 100.0

    print("Eigenvector Centrality")
    print(f"Avg bot: {avg_bot_eigen}")
    print(f"Avg human: {avg_human_eigen}")
    print(f"Difference: {diff_between_eigen}")

    print("\nKatz Centrality")
    print(f"Avg bot: {avg_bot_katz}")
    print(f"Avg human: {avg_human_katz}")
    print(f"Difference: {diff_between_katz}")

    results["avg_bot_eigenvector"] = avg_bot_eigen
    results["avg_human_eigenvector"] = avg_human_eigen
    results["diff_eigenvector"] = diff_between_eigen

    results["avg_bot_katz"] = avg_bot_katz
    results["avg_human_katz"] = avg_human_katz
    results["diff_katz"] = diff_between_katz


if __name__ == "__main__":
    
    G = setup_graph()
    bots = get_bot_nodes()
    humans = get_human_nodes()
    
    calculate_pagerank()
    bot_analysis()
    degree_centrality_analysis()
    advanced_centrality_analysis()

    with open("results-full.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Results saved to results-full.json")