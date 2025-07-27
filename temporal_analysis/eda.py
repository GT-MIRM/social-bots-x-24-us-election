import duckdb, pyarrow.dataset as ds
import pyarrow as pa
import pyarrow.csv as pc
from pyarrow.csv import ConvertOptions
import pyarrow.parquet as pq
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.dates import DateFormatter
import matplotlib.dates as mdates

small_fig_size = (4, 3)
small_wide_fig_size = (6, 3)
small_title_font_size = 9
small_xlabel_font_size = 9
small_ylabel_font_size = 9
small_legend_font_size = 8
small_xtick_font_size = 9
small_ytick_font_size = 9

color_humans = "orange"
color_bots = "purple"

barh_thickness = 0.5
barh_fig_size = (4, 6)

convert_opts = ConvertOptions(include_columns=['user_id', 'prediction'],
                              column_types={'user_id': pa.utf8(), 'prediction': pa.int32()},
                              null_values=["None"])
table = pc.read_csv('data/ensemble_predictions.csv', convert_options=convert_opts)
pq.write_table(table, "data/ensemble_predictions.parquet")

tweets = ds.dataset("data/x-24-us-election-parquet-v6", format="parquet", partitioning="hive")
duckdb.register("tweets", tweets)

preds = ds.dataset("data/ensemble_predictions.parquet", format="parquet")
duckdb.register("preds", preds)


def human_fmt(x, _):
    if   x >= 1_000_000:
        return f'{x/1_000_000:.1f} M'
    elif x >= 1_000:
        return f'{x/1_000:.0f} K'
    else:
        return f'{x:.0f}'

#
# Monthly Tweets in 2024
#
monthly_2024 = duckdb.query("""
    SELECT
      t.month                     AS month,
      SUM(CASE WHEN p.prediction = 0 THEN 1 ELSE 0 END) AS human,
      SUM(CASE WHEN p.prediction = 1 THEN 1 ELSE 0 END) AS bot
    FROM tweets AS t
    JOIN preds  AS p USING(user_id)
    WHERE t.year = 2024
      AND t.month BETWEEN 5 AND 11
    GROUP BY t.month
    ORDER BY t.month
""").to_df()

monthly_2024['month_dt'] = pd.to_datetime(
    monthly_2024['month'].astype(str) + '-01-2024',
    format='%m-%d-%Y'
)

fig, ax = plt.subplots(1, 1, figsize=small_fig_size)
ax.plot(
    monthly_2024['month_dt'],
    monthly_2024['bot'],
    color=color_bots,
    linewidth=2,
    label='Bots per month'
)

ax.set_title("Tweets by Bots per Month (2024)", fontsize=small_title_font_size)
ax.set_xlabel("Month", fontsize=small_xlabel_font_size)
ax.set_ylabel("Number of Tweets", fontsize=small_ylabel_font_size)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b')) # formatter to show abbreviated month
ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
# fig.autofmt_xdate()
ax.grid(True, which='both', axis='both', linestyle='--', alpha=0.6)
plt.xticks(fontsize=small_xtick_font_size)
plt.yticks(fontsize=small_ytick_font_size)
plt.tight_layout()
# plt.show()
plt.savefig("images/monthly_bot_tweets_2024.png", bbox_inches='tight', dpi=300)
plt.close()

fig, ax = plt.subplots(1, 1, figsize=small_fig_size)
ax.plot(
    monthly_2024['month_dt'],
    monthly_2024['human'],
    color=color_humans,
    linewidth=2,
    label='Humans per month'
)
ax.set_title("Tweets by Humans per Month (2024)", fontsize=small_title_font_size)
ax.set_xlabel("Month", fontsize=small_xlabel_font_size)
ax.set_ylabel("Number of Tweets", fontsize=small_ylabel_font_size)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b')) # formatter to show abbreviated month
ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
# fig.autofmt_xdate()
ax.grid(True, which='both', axis='both', linestyle='--', alpha=0.6)
plt.xticks(fontsize=small_xtick_font_size)
plt.yticks(fontsize=small_ytick_font_size)
plt.tight_layout()
# plt.show()
plt.savefig("images/monthly_human_tweets_2024.png", bbox_inches='tight', dpi=300)
plt.close()

# Monthly tweets (bots + humans) in one figure
fig, ax = plt.subplots(figsize=small_wide_fig_size)

ax.plot(monthly_2024['month_dt'], monthly_2024['bot'], linewidth=2, color=color_bots, label='Bots')
ax.plot(monthly_2024['month_dt'], monthly_2024['human'], linewidth=2, color=color_humans, label='Humans')

ax.set_title("Tweets per Month (2024)", fontsize=small_title_font_size)
ax.set_xlabel("Month", fontsize=small_xlabel_font_size)
ax.set_ylabel("Number of Tweets", fontsize=small_ylabel_font_size)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
ax.grid(True, which='both', axis='both', linestyle='--', alpha=0.6)
ax.legend(fontsize=small_legend_font_size, loc='upper left')

plt.xticks(fontsize=small_xtick_font_size)
plt.yticks(fontsize=small_ytick_font_size)
plt.tight_layout()
plt.savefig("images/monthly_tweets_2024.png", bbox_inches='tight', dpi=300)
plt.close()


#
#  Daily Tweets in July 2024
#
daily_july = duckdb.query("""
    SELECT
        t.date,
        SUM(CASE WHEN p.prediction = 0 THEN 1 ELSE 0 END) AS human,
        SUM(CASE WHEN p.prediction = 1 THEN 1 ELSE 0 END) AS bot
    FROM tweets AS t
    JOIN preds  AS p
      USING (user_id)
    WHERE t.year = 2024 and month >= 7 and month < 8
    GROUP  BY t.date
    ORDER  BY t.date
""").to_df()

fig, ax = plt.subplots(1, 1, figsize=small_fig_size)
ax.plot(
    daily_july['date'],
    daily_july['bot'],
    color=color_bots,
    linewidth=2,
    label='Bots per day'
)

ax.set_title("Tweets by Bots per Day (July 2024)", fontsize=small_title_font_size)
ax.set_xlabel("Date (UTC)", fontsize=small_xlabel_font_size)
ax.set_ylabel("Number of Tweets", fontsize=small_ylabel_font_size)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
ax.xaxis.set_major_formatter(DateFormatter('%b %d'))
fig.autofmt_xdate() # Rotate x-ticks
ax.grid(True, which='both', axis='both', linestyle='--', alpha=0.6)
plt.xticks(fontsize=small_xtick_font_size)
plt.yticks(fontsize=small_ytick_font_size)
plt.tight_layout()
# plt.show()
plt.savefig("images/daily_bot_tweets_jul_2024.png", bbox_inches='tight', dpi=300)
plt.close()

fig, ax = plt.subplots(1, 1, figsize=small_fig_size)
ax.plot(
    daily_july['date'],
    daily_july['human'],
    color=color_humans,
    linewidth=2,
    label='Humans per day'
)
ax.set_title("Tweets by Humans per Day (July 2024)", fontsize=small_title_font_size)
ax.set_xlabel("Date (UTC)", fontsize=small_xlabel_font_size)
ax.set_ylabel("Number of Tweets", fontsize=small_ylabel_font_size)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
ax.xaxis.set_major_formatter(DateFormatter('%b %d'))
fig.autofmt_xdate() # Rotate x-ticks
ax.grid(True, which='both', axis='both', linestyle='--', alpha=0.6)
plt.xticks(fontsize=small_xtick_font_size)
plt.yticks(fontsize=small_ytick_font_size)
plt.tight_layout()
# plt.show()
plt.savefig("images/daily_human_tweets_jul_2024.png", bbox_inches='tight', dpi=300)
plt.close()

# Combine daily tweets into one figure
fig, ax = plt.subplots(figsize=small_wide_fig_size)
ax.plot(daily_july['date'], daily_july['bot'], linewidth=2, color=color_bots, label='Bots')
ax.plot(daily_july['date'], daily_july['human'], linewidth=2, color=color_humans, label='Humans')

ax.set_title("Tweets per Day (July 2024)", fontsize=small_title_font_size)
ax.set_xlabel("Date (UTC)", fontsize=small_xlabel_font_size)
ax.set_ylabel("Number of Tweets", fontsize=small_ylabel_font_size)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
ax.xaxis.set_major_formatter(DateFormatter('%b %d'))
ax.grid(True, which='both', axis='both', linestyle='--', alpha=0.6)
ax.legend(fontsize=small_legend_font_size, loc='upper left')

plt.xticks(fontsize=small_xtick_font_size)
plt.yticks(fontsize=small_ytick_font_size)
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig("images/daily_tweets_jul_2024.png", bbox_inches='tight', dpi=300)
plt.close()

#
# Daily Tweets in November 2024
#
daily_november = duckdb.query("""
    SELECT
        t.date,
        SUM(CASE WHEN p.prediction = 0 THEN 1 ELSE 0 END) AS human,
        SUM(CASE WHEN p.prediction = 1 THEN 1 ELSE 0 END) AS bot
    FROM tweets AS t
    JOIN preds  AS p
      USING (user_id)
    WHERE t.year = 2024 and month = 11
    GROUP  BY t.date
    ORDER  BY t.date
""").to_df()

fig, ax = plt.subplots(1, 1, figsize=small_fig_size)
ax.plot(
    daily_november['date'],
    daily_november['bot'],
    color=color_bots,
    linewidth=2,
    label='Bots per day'
)

ax.set_title("Tweets by Bots per Day (November 2024)", fontsize=small_title_font_size)
ax.set_xlabel("Date (UTC)", fontsize=small_xlabel_font_size)
ax.set_ylabel("Number of Tweets", fontsize=small_ylabel_font_size)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
ax.xaxis.set_major_formatter(DateFormatter('%b %d')) # format dates nicely
fig.autofmt_xdate() # Rotate x-ticks
ax.grid(True, which='both', axis='both', linestyle='--', alpha=0.6)
plt.xticks(fontsize=small_xtick_font_size)
plt.yticks(fontsize=small_ytick_font_size)
plt.tight_layout()
# plt.show()
plt.savefig("images/daily_bot_tweets_nov_2024.png", bbox_inches='tight', dpi=300)
plt.close()

fig, ax = plt.subplots(1, 1, figsize=small_fig_size)
ax.plot(
    daily_november['date'],
    daily_november['human'],
    color=color_humans,
    linewidth=2,
    label='Humans per day'
)

ax.set_title("Tweets by Humans per Day (November 2024)", fontsize=small_title_font_size)
ax.set_xlabel("Date", fontsize=small_xlabel_font_size)
ax.set_ylabel("Number of Tweets", fontsize=small_ylabel_font_size)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
ax.xaxis.set_major_formatter(DateFormatter('%b %d'))
fig.autofmt_xdate() # Rotate x-ticks
ax.grid(True, which='both', axis='both', linestyle='--', alpha=0.6)
plt.xticks(fontsize=small_xtick_font_size)
plt.yticks(fontsize=small_ytick_font_size)
plt.tight_layout()
# plt.show()
plt.savefig("images/daily_human_tweets_nov_2024.png", bbox_inches='tight', dpi=300)
plt.close()

#
# Top 20 Hashtags by Humans – May–Nov 2024
#
top_tags_human = duckdb.query("""
    WITH human_tweets AS
    (
        SELECT t.hashtags
        FROM tweets AS t
        JOIN preds AS p
        USING(user_id)
        WHERE t.year = 2024
          AND t.month BETWEEN 5 AND 11
          AND t.lang = 'en'
          AND p.prediction = 0
    )
    SELECT
      ht AS tag,
      COUNT(*) AS n
    FROM human_tweets,
         UNNEST(hashtags) AS u(ht)
    WHERE ht <> ''
    GROUP BY tag
    ORDER BY n DESC
    LIMIT 20
""").to_df()

fig, ax = plt.subplots(figsize=barh_fig_size)

tags   = top_tags_human['tag'].tolist()
counts = top_tags_human['n'].tolist()
y_pos  = range(len(tags))

ax.barh(y_pos, counts, color=color_humans, height=barh_thickness)
ax.set_yticks(y_pos)
ax.set_yticklabels(tags, fontsize=small_xtick_font_size)
ax.invert_yaxis() # Largest count at the top

ax.set_title("Top 20 Hashtags by Humans – May–Nov 2024",
             fontsize=small_title_font_size)
ax.set_xlabel("Occurrences", fontsize=small_xlabel_font_size)

# Format x-axis numbers
ax.xaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
ax.tick_params(axis='x', which='major', labelsize=small_xtick_font_size)

# Tighten the y-axis to the data
ax.autoscale(enable=True, axis='y', tight=True)

ax.grid(True, axis='x', linestyle='--', alpha=0.6)
plt.tight_layout()
# plt.show()
plt.savefig("images/top20_hashtags_humans_may_nov_2024.png", bbox_inches='tight', dpi=300)
plt.close()

# save human top-20 as a text file
top_tags_human.to_csv(
    "images/top20_hashtags_humans.txt",
    sep="\t",           # or use comma if you prefer .csv
    index=False,        # don’t write the DataFrame index
    header=True         # include columns “tag” and “n”
)

# ── Top 20 Hashtags by Bots - May–Nov 2024 ─────────────────────────────
top_tags_bot = duckdb.query("""
    WITH bot_tweets AS
    (
        SELECT t.hashtags
        FROM tweets AS t
        JOIN preds  AS p USING(user_id)
        WHERE t.year = 2024
          AND t.month BETWEEN 5 AND 11
          AND t.lang = 'en'
          AND p.prediction = 1
    )
    SELECT
      ht AS tag,
      COUNT(*) AS n
    FROM bot_tweets,
         UNNEST(hashtags) AS u(ht)
    WHERE ht <> ''
    GROUP BY tag
    ORDER BY n DESC
    LIMIT 20
""").to_df()

fig, ax = plt.subplots(figsize=barh_fig_size)
tags   = top_tags_bot['tag'].tolist()
counts = top_tags_bot['n'].tolist()
y_pos  = range(len(tags))

ax.barh(y_pos, counts, color=color_bots, height=barh_thickness)
ax.set_yticks(y_pos)
ax.set_yticklabels(tags, fontsize=small_xtick_font_size)
ax.invert_yaxis() # Largest count at the top
ax.set_title("Top 20 Hashtags by Bots – May–Nov 2024",
             fontsize=small_title_font_size)
ax.set_xlabel("Occurrences", fontsize=small_xlabel_font_size)

# Format x-axis numbers
ax.xaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
ax.tick_params(axis='x', which='major', labelsize=small_xtick_font_size)

# Tighten the y-axis to the data
ax.autoscale(enable=True, axis='y', tight=True)

ax.grid(True, axis='x', linestyle='--', alpha=0.6)
plt.tight_layout()
# plt.show()
plt.savefig("images/top20_hashtags_bots_may_nov_2024.png", bbox_inches='tight', dpi=300)
plt.close()

# save bot top-20
top_tags_bot.to_csv(
    "images/top20_hashtags_bots.txt",
    sep="\t",
    index=False,
    header=True
)

#
# Daily Hashtag Usage by Category (May–Nov 2024)
#

# Hashtag categories
repub_tags = {
    "maga", "maga2024", "makeamericagreatagain", "trump2024", "donaldtrump", "trumpvance2024", "trump2024vance", "fjb",
    "trump","republican", "republicans", "gop", "trump2024tosaveamerica", "kag", "trumpsupporters", "trumptrain",
    "ultramaga", "rnc", "conservative", "conservatives"
}
dem_tags   = {
    "biden", "bidenharris2024", "joebiden", "kamala", "kamalaharris", "harris", "harriswalz", "harris2024", "harriswalz2024",
    "democrat", "democrats", "biden2024", "dnc", "voteblue2024", "voteblue2024"
}
third_tags = {
    "project2025", "otherparty2024", "voteblue", "greenparty", "independentparty", "libertarian", "libertarianparty", "constitutionparty"
}

def categorize_tag(ht: str) -> str:
    ht = ht.lower().lstrip("#")
    if ht in repub_tags:
        return "Republican"
    if ht in dem_tags:
        return "Democrat"
    if ht in third_tags:
        return "Third Party"
    return "Neutral"

df_hash = duckdb.query("""
    SELECT
      t.date AS date,
      UNNEST(t.hashtags) AS tag
    FROM tweets AS t
    JOIN preds  AS p
    USING(user_id)
    WHERE t.year = 2024
      AND t.month BETWEEN 5 AND 11
      AND t.lang = 'en'
""").to_df()

df_hash["category"] = df_hash["tag"].apply(categorize_tag)

df_hash["date"] = pd.to_datetime(df_hash["date"]).dt.normalize()

# group by the day + category
daily_cat = (
    df_hash
      .groupby(["date", "category"])
      .size()
      .unstack(fill_value=0)
      .sort_index()
)

fig, ax = plt.subplots(figsize=(10, 4))
colors = {
    "Neutral":    "lightgray",
    "Republican": "red",
    "Democrat":   "blue",
    "Third Party":"green"
}

# Plot each category
for cat, col in colors.items():
    ax.plot(daily_cat.index, daily_cat[cat], label=cat, color=col, linewidth=1.5)

ax.set_title("Daily Hashtag Usage by Category (May–Nov 2024)", fontsize=small_title_font_size)
ax.set_xlabel("Date (UTC)", fontsize=small_xlabel_font_size)
ax.set_ylabel("Number of Hashtags", fontsize=small_ylabel_font_size)

ax.xaxis.set_major_locator(mdates.DayLocator(interval=7)) # weekly major ticks
ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1)) # daily minor ticks
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
ax.autoscale(enable=True, axis='x', tight=True) # tighten the x‐axis to the data
ax.grid(True, axis="both", linestyle="--", alpha=0.4)
ax.legend(fontsize=small_legend_font_size, loc='upper left')

fig.autofmt_xdate()
plt.tight_layout()
plt.savefig("images/daily_hashtags_by_category.png", bbox_inches='tight', dpi=300)
# plt.show()

# Annotate with key dates
# key dates
events = {
    'Assass. Attempt': '2024-07-13',  # July 13th 6:11pm ET -> 10:11pm UTC
    'RNC Convention': '2024-07-15',  # July 15–18 in Anaheim
    "Biden Withdrawal": '2024-07-21',  # July 21 1:45pm ET -> 5:45pm UTC
    'DNC Convention': '2024-08-19',  # Aug 19–22 in Chicago
    '1st Pres Debate': '2024-06-28',  # June 27 9pm ET -> June 28 1am UTC
    "Harris Nomination": '2024-08-05', # August 5 6:00pm ET -> 10:00pm UTC
    '2nd Pres Debate': '2024-09-11',  # Sep 10 9pm ET -> Sep 11 1am UTC
    '2nd Assass. Attempt': '2024-09-14',  # Sep 14 1:31 pm ET -> 5:31pm UTC
    'Vice Pres Debate': '2024-10-02',  # Oct 1 9pm ET -> Oct 2 1m UTC
    "Biden 'Garbage' Comment": '2024-10-29',
    'Election Day': '2024-11-05'
}
events = {k: pd.to_datetime(v) for k, v in events.items()}

# Add vertical lines for each event
ylim = ax.get_ylim()
for label, dt in events.items():
    # Dashed line
    ax.axvline(dt, color='purple', linestyle='--', linewidth=1.0, alpha=0.5)
    # Label it near the top
    ax.text(
        dt, ylim[1]*0.95, label,
        rotation=90, va='top', ha='right',
        fontsize=7, color='purple', alpha=0.8
    )

fig.autofmt_xdate()
plt.tight_layout()
plt.savefig("images/daily_hashtags_by_category_annotated.png", bbox_inches='tight', dpi=300)
# plt.show()
plt.close()


df_hash = duckdb.query("""
    SELECT
      t.date AS date,
      UNNEST(t.hashtags) AS tag,
      p.prediction AS pred
    FROM tweets AS t
    JOIN preds AS p
    USING(user_id)
    WHERE t.year = 2024
      AND t.month BETWEEN 5 AND 11
      AND t.lang = 'en'
""").to_df()

# Categorize and normalize dates
df_hash["category"] = df_hash["tag"].apply(categorize_tag)
df_hash["date"] = pd.to_datetime(df_hash["date"]).dt.normalize()

# Plot one figure per type
for label, pred_val in [("Humans", 0), ("Bots", 1)]:
    daily = (
        df_hash[df_hash["pred"] == pred_val]
        .groupby(["date", "category"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    for cat, col in colors.items():
        ax.plot(daily.index, daily.get(cat, 0), label=cat, color=col, linewidth=1.5)

    ax.set_title(f"Daily Hashtag Usage by Category (May–Nov 2024) – {label}", fontsize=small_title_font_size)
    ax.set_xlabel("Date (UTC)", fontsize=small_xlabel_font_size)
    ax.set_ylabel("Number of Hashtags", fontsize=small_ylabel_font_size)

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax.xaxis.set_minor_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(human_fmt))
    ax.autoscale(enable=True, axis='x', tight=True)
    ax.grid(True, axis="both", linestyle="--", alpha=0.4)
    ax.legend(fontsize=small_legend_font_size, title_fontsize=small_legend_font_size, loc="upper left")

    events = {
        'Assass. Attempt': '2024-07-13',  # July 13th 6:11pm ET -> 10:11pm UTC
        'RNC Convention': '2024-07-15',  # July 15–18 in Anaheim
        "Biden Withdrawal": '2024-07-21',  # July 21 1:45pm ET -> 5:45pm UTC
        'DNC Convention': '2024-08-19',  # Aug 19–22 in Chicago
        '1st Pres Debate': '2024-06-28',  # June 27 9pm ET -> June 28 1am UTC
        "Harris Nomination": '2024-08-05', # August 5 6:00pm ET -> 10:00pm UTC
        '2nd Pres Debate': '2024-09-11',  # Sep 10 9pm ET -> Sep 11 1am UTC
        '2nd Assass. Attempt': '2024-09-14',  # Sep 14 1:31 pm ET -> 5:31pm UTC
        'Vice Pres Debate': '2024-10-02',  # Oct 1 9pm ET -> Oct 2 1m UTC
        "Biden 'Garbage' Comment": '2024-10-29',
        'Election Day': '2024-11-05'
    }
    events = {k: pd.to_datetime(v) for k, v in events.items()}

    # Add vertical lines for each event
    ylim = ax.get_ylim()
    for evt_label, dt in events.items():
        ax.axvline(dt, color='purple', linestyle='--', linewidth=1.0, alpha=0.5)
        ax.text(
            dt, ylim[1]*0.95, evt_label,
            rotation=90, va='top', ha='right',
            fontsize=7.5, color='purple', alpha=0.9
        )

    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(f"images/daily_hashtags_by_category_{label.lower()}_annotated.png", bbox_inches="tight", dpi=300)
    plt.close()
    # plt.show()