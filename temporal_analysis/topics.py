import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.csv as pc
import pyarrow.parquet as pq
from pyarrow.csv import ConvertOptions
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from hdbscan import HDBSCAN
from pathlib import Path

convert_opts = ConvertOptions(include_columns=['user_id', 'prediction'],
                              column_types={'user_id': pa.utf8(), 'prediction': pa.int32()},
                              null_values=["None"])
table = pc.read_csv('data/ensemble_predictions.csv', convert_options=convert_opts)
pq.write_table(table, "data/ensemble_predictions.parquet")

tweets = ds.dataset("data/x-24-us-election-parquet-v6", format="parquet", partitioning="hive")
preds = ds.dataset("data/ensemble_predictions.parquet", format="parquet")
duckdb.register("tweets", tweets)
duckdb.register("preds", preds)

def model_topics(pred_val, label, reduce_topics=True, nr_topics=50):
    print(f"Modeling hashtag topics by {label}...")

    hashtag_df = duckdb.query(f"""
        SELECT
            t.tweet_id,
            to_timestamp(epoch) AS created_at,
            lower(ht) AS hashtag
        FROM tweets AS t
        JOIN preds AS p USING (user_id)
        CROSS JOIN UNNEST(t.hashtags) AS u(ht)
        WHERE t.year  = 2024
        AND t.month BETWEEN 5 AND 11
        AND t.lang  = 'en'
        AND p.prediction = {pred_val}
        AND ht <> ''
    """).to_df()

    doc_df = (hashtag_df.groupby("tweet_id", as_index=False)
              .agg(created_at=("created_at", "first"), tags=("hashtag", lambda s: pd.unique(s))))

    doc_df["doc"] = doc_df["tags"].apply(" ".join)
    doc_df["created_at"] = pd.to_datetime(doc_df["created_at"], utc=True)

    documents = doc_df["doc"]
    timestamps = doc_df["created_at"]

    vectorizer = CountVectorizer(min_df=0.03, max_df=0.5)
    hdbscan_model = HDBSCAN(min_cluster_size=500, min_samples=10)

    topic_model = BERTopic(
        vectorizer_model=vectorizer,
        hdbscan_model=hdbscan_model,
        calculate_probabilities=False,
        verbose=True
    )

    topics, _ = topic_model.fit_transform(documents)

    out_dir = Path(f"outputs/{label}")
    out_dir.mkdir(parents=True, exist_ok=True)

    topic_model.save(out_dir/"bertopic_hashtags", save_embedding_model=False)

    print("How many topics were found?")
    print(len(topic_model.get_topic_info()))

    if reduce_topics:
        # Merge similar topics and reduce the number of topics
        topic_model.reduce_topics(documents, nr_topics=nr_topics)
        topic_model.save(out_dir/"bertopic_hashtags_reduced", save_embedding_model=False)
        topics = topic_model.topics_ # Access updated topics

    month_bins = timestamps.dt.to_period("M").dt.to_timestamp()

    topics_over_time = topic_model.topics_over_time(docs=documents,
                                                    topics=topics,
                                                    timestamps=month_bins,
                                                    nr_bins=None)

    topics_over_time.to_parquet(out_dir/"topics_over_time.parquet")
    topic_words = topic_model.get_topic_info() # Export top words per topic
    topic_words.to_csv(out_dir/"topic_words.csv", index=False)

    fig_title = f"Hashtag Topics over Time - {label.capitalize()}"

    top10_topics_over_time = topic_model.visualize_topics_over_time(topics_over_time,
                                                                    top_n_topics=10,
                                                                    title=fig_title,
                                                                    width=1800, height=900)
    top10_topics_over_time.update_layout(yaxis_title="Tweets per Month")
    top10_topics_over_time.write_html(out_dir/"topics_over_time_top10.html", include_plotlyjs="cdn")

    bar_top10 = topic_model.visualize_barchart(top_n_topics=10)
    bar_top10.write_html(out_dir/"topics_barchart_top10.html", include_plotlyjs="cdn")

    viz_hierarchy_top10 = topic_model.visualize_hierarchy(top_n_topics=10)
    viz_hierarchy_top10.write_html(out_dir/"topics_hierarchy_top10.html", include_plotlyjs="cdn")


for pred_val, label in [(0, "humans"), (1, "bots")]:
    model_topics(pred_val, label, reduce_topics=True, nr_topics=300)
