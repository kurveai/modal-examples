# # Predict RelBench post votes from three-hop GraphReduce features

# This example uses [RelBench rel-stack](https://huggingface.co/datasets/stanford-star/relbench-v1/tree/main/rel-stack)
# and [GraphReduce](https://github.com/wesmadrigal/GraphReduce) to materialize
# features for `post-votes`. The pinned task SQL counts upvotes in the 91 days
# after each prediction cutoff. Send historical labeled rows as context to
# the Kumo Tabular `/predict` endpoint. The pretrained model predicts from
# those examples in context with no training or weight updates.
#
# Deploy `tfm_endpoint.py` and copy the Server URL. Set `MODAL_PROXY_TOKEN_ID`
# and `MODAL_PROXY_TOKEN_SECRET` from a
# [Modal Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth).
#
# ```bash
# modal deploy 05_inference/tfm-inference/tfm_endpoint.py
# export TFM_URL="https://<your-server>.us-west.modal.direct"
# uv run --script 05_inference/tfm-inference/relstack_post_votes.py \
#   --endpoint-url "$TFM_URL" --output-dir ./relstack-post-votes
# ```
# The example writes the selected features to `features.parquet` and one
# prediction per sampled validation post to `predictions.csv`.

# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "graphreduce[duckdb]==1.10.25",
#   "huggingface-hub==1.7.2",
#   "pyarrow==23.0.1",
#   "pytz",
# ]
# ///

import argparse
import json
import logging
import math
import os
from pathlib import Path
from time import monotonic, sleep

import duckdb
import httpx
import pandas as pd
import structlog
from graphreduce.enum import ComputeLayerEnum, PeriodUnit
from graphreduce.graph_reduce import GraphReduce
from graphreduce.node import DuckdbNode
from huggingface_hub import snapshot_download

DATASET = "stanford-star/relbench-v1"
REVISION = "74d89ccbd2bb52f9eb3e16345e1d0c0b7995e2ca"
HORIZON_DAYS = 91  # `timedelta` in the pinned post-votes manifest
LOOKBACK_DAYS = 365
DEPTH = 3
SEED = 42
KEYS = ["PostId", "timestamp"]
TARGET = "popularity"
FEATURES = [
    "question__gr_parent_age_days",
    "direct_vote_Id_count",
    "direct_vote_seconds_since_last",
    "direct_vote_num_events_30d",
    "direct_vote_num_events_90d",
    "history_Id_count",
    "history_num_events_90d",
    "history_vote_Id_count_sum",
    "history_vote_num_events_90d_sum",
]


def load_relstack(cache_dir):
    snapshot = snapshot_download(
        DATASET,
        repo_type="dataset",
        revision=REVISION,
        cache_dir=cache_dir,
        allow_patterns=[
            "rel-stack/db/posts.parquet",
            "rel-stack/db/users.parquet",
            "rel-stack/db/votes.parquet",
            "rel-stack/tasks/post-votes/train.parquet",
            "rel-stack/tasks/post-votes/val.parquet",
        ],
    )
    return Path(snapshot) / "rel-stack"


def sample_task_rows(dataset, context_rows, query_rows):
    tasks = dataset / "tasks" / "post-votes"
    validation = pd.read_parquet(tasks / "val.parquet", columns=[*KEYS, TARGET])
    query_cutoff = validation["timestamp"].max()
    query = validation.loc[validation["timestamp"] == query_cutoff].sample(
        n=query_rows, random_state=SEED
    )

    # A context label must have finished its entire 91-day observation window
    # by the query cutoff. Keep context and query post IDs disjoint too.
    latest_context = query_cutoff - pd.Timedelta(days=HORIZON_DAYS)
    historical = pd.read_parquet(
        tasks / "train.parquet",
        columns=[*KEYS, TARGET],
        filters=[("timestamp", "<=", latest_context.to_pydatetime())],
    )
    context_cutoff = historical["timestamp"].max()
    context = historical.loc[
        (historical["timestamp"] == context_cutoff)
        & ~historical["PostId"].isin(query["PostId"])
    ].sample(n=context_rows, random_state=SEED)
    return context, query


# ## Materialize each cutoff independently

# The graph has a direct question-to-upvotes edge and a three-hop path from
# question to author to the author's posts to their upvotes. Read only the
# IDs and timestamps needed for the graph. Every source is restricted to
# records available at the requested cutoff before GraphReduce runs. GraphReduce
# reduces posts and votes from the 365-day window before that cutoff.


def materialize(dataset, task_rows):
    cutoff = task_rows["timestamp"].iloc[0].to_pydatetime()
    with duckdb.connect() as con:
        for table in ("posts", "votes", "users"):
            con.read_parquet(str(dataset / "db" / f"{table}.parquet")).create_view(
                f"{table}_source"
            )
        con.register("sampled_posts", task_rows[["PostId"]])
        con.execute(
            """CREATE TEMP TABLE questions AS
               SELECT p.Id, p.OwnerUserId, p.CreationDate
               FROM posts_source p JOIN sampled_posts s ON p.Id = s.PostId
               WHERE p.PostTypeId = 1 AND p.CreationDate <= ?""",
            [cutoff],
        )
        con.execute(
            """CREATE TEMP TABLE authors AS
               SELECT Id, CreationDate FROM users_source
               WHERE CreationDate <= ? AND Id IN (SELECT OwnerUserId FROM questions)""",
            [cutoff],
        )
        con.execute(
            """CREATE TEMP TABLE author_posts AS
               SELECT Id, OwnerUserId, CreationDate FROM posts_source
               WHERE CreationDate <= ? AND OwnerUserId IN (SELECT Id FROM authors)""",
            [cutoff],
        )
        con.execute(
            """CREATE TEMP TABLE observed_upvotes AS
               SELECT Id, PostId, CreationDate FROM votes_source
               WHERE VoteTypeId = 2 AND CreationDate <= ?
                 AND PostId IN (SELECT Id FROM questions UNION SELECT Id FROM author_posts)""",
            [cutoff],
        )

        def node(table, prefix, *foreign_keys):
            return DuckdbNode(
                fpath=table,
                prefix=prefix,
                pk="Id",
                date_key="CreationDate",
                columns=["Id", "CreationDate", *foreign_keys],
            )

        question = node("questions", "question", "OwnerUserId")
        author = node("authors", "author")
        history = node("author_posts", "history", "OwnerUserId")
        direct_votes = node("observed_upvotes", "direct_vote", "PostId")
        history_votes = node("observed_upvotes", "history_vote", "PostId")
        graph = GraphReduce(
            name="relstack-post-votes",
            parent_node=question,
            compute_layer=ComputeLayerEnum.duckdb,
            sql_client=con,
            cut_date=cutoff,
            compute_period_val=LOOKBACK_DAYS,
            compute_period_unit=PeriodUnit.day,
            auto_features=True,
            auto_feature_hops_back=DEPTH,
            auto_feature_hops_front=0,
            feature_families=["base"],
            feature_propagation_max_functions_per_column=1,
            train=False,
        )
        # A question has one author. The other edges roll up many child rows.
        graph.add_entity_edge(question, author, "OwnerUserId", "Id", reduce=False)
        graph.add_entity_edge(author, history, "Id", "OwnerUserId")
        graph.add_entity_edge(history, history_votes, "Id", "PostId")
        graph.add_entity_edge(question, direct_votes, "Id", "PostId")
        graph.do_transformations_sql()
        features = con.table(question._cur_data_ref).df()

    features = features.rename(columns={"question_Id": "PostId"})
    frame = task_rows.merge(features, on="PostId", how="inner", validate="one_to_one")
    if len(frame) != len(task_rows):
        raise ValueError(f"Some sampled posts are missing at cutoff {cutoff}")
    return frame


# ## Predict from materialized rows

# Send the same feature columns for context and query rows. Post IDs, cutoff
# timestamps, and query labels stay local. The endpoint returns the model's
# median prediction for each query row in order.


def predict(endpoint_url, payload):
    headers = {}
    token_id = os.getenv("MODAL_PROXY_TOKEN_ID")
    token_secret = os.getenv("MODAL_PROXY_TOKEN_SECRET")
    if bool(token_id) != bool(token_secret):
        raise ValueError("Set both Modal Proxy Token environment variables")
    if token_id and token_secret:
        if httpx.URL(endpoint_url).scheme != "https":
            raise ValueError("Use an HTTPS endpoint URL with a Modal Proxy Token")
        headers.update({"Modal-Key": token_id, "Modal-Secret": token_secret})
    url = f"{endpoint_url.rstrip('/')}/predict"
    deadline = monotonic() + 120
    with httpx.Client(headers=headers, timeout=60) as client:
        while True:
            response = client.post(url, json=payload)
            if response.status_code in (401, 403):
                raise RuntimeError("The endpoint requires a valid Modal Proxy Token")
            if response.status_code != 503 or monotonic() >= deadline:
                response.raise_for_status()
                return response.json()["predictions"]
            # A Modal Server can return 503 while its first replica starts.
            sleep(2)


def main(endpoint_url, output_dir, cache_dir, context_rows, query_rows):
    if context_rows < 2 or query_rows < 1:
        raise ValueError("Provide at least two context rows and one query row")
    dataset = load_relstack(cache_dir)
    context_labels, query_labels = sample_task_rows(dataset, context_rows, query_rows)
    context = materialize(dataset, context_labels)
    query = materialize(dataset, query_labels)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [
            context[[*KEYS, *FEATURES]].assign(split="context"),
            query[[*KEYS, *FEATURES]].assign(split="query"),
        ],
        ignore_index=True,
    ).to_parquet(output_dir / "features.parquet", index=False)
    print(
        f"Materialized {len(FEATURES)} features for {len(context)} context and {len(query)} query rows",
        flush=True,
    )

    predictions = predict(
        endpoint_url,
        {
            "task": "regression",
            "context": json.loads(
                context[FEATURES].to_json(orient="records", double_precision=15)
            ),
            "labels": context[TARGET].tolist(),
            "query": json.loads(
                query[FEATURES].to_json(orient="records", double_precision=15)
            ),
        },
    )
    if len(predictions) != len(query) or not all(
        math.isfinite(value) for value in predictions
    ):
        raise ValueError("The endpoint must return one finite prediction per query row")
    results = query[[*KEYS, TARGET]].rename(columns={TARGET: "actual_upvotes"})
    results["predicted_upvotes"] = predictions
    results.to_csv(output_dir / "predictions.csv", index=False)
    print(results.head(10).to_string(index=False))
    print(
        f"Endpoint MAE {results['predicted_upvotes'].sub(results['actual_upvotes']).abs().mean():.4f}"
    )
    print(
        f"Context median baseline MAE {results['actual_upvotes'].sub(context[TARGET].median()).abs().mean():.4f}"
    )


if __name__ == "__main__":
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING)
    )
    parser = argparse.ArgumentParser(
        description="Predict RelBench rel-stack post-votes with Kumo Tabular"
    )
    parser.add_argument(
        "--endpoint-url", required=True, help="Base URL of the TFM Server"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("relstack-post-votes"))
    parser.add_argument(
        "--cache-dir", type=Path, help="Optional Hugging Face dataset cache"
    )
    parser.add_argument("--context-rows", type=int, default=512)
    parser.add_argument("--query-rows", type=int, default=128)
    main(**vars(parser.parse_args()))
