# ---
# cmd: ["modal", "run", "05_inference/tfm-inference/tfm_endpoint.py"]
# ---

# # Serve a tabular foundation model with a Modal Server

# Modal's [managed Endpoints](https://modal.com/docs/guide/endpoints) use a
# catalog of supported model architectures and run on `@app.server()`. This
# example uses that same [Server primitive](https://modal.com/docs/guide/servers)
# to host [Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular) with a JSON
# API for tabular data. The client predicts the species of unseen penguins from
# bill and flipper measurements.

import argparse
import csv
import io
import json
import random
import subprocess
import sys
from collections import defaultdict
from urllib.request import urlopen

import modal
from kumo_tabular import MODEL_SIZE, image

app = modal.App("example-tfm-endpoint")
PORT = 8000
DATA_URL = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
FEATURES = ("bill_length_mm", "bill_depth_mm", "flipper_length_mm")


def prediction_api(model, device):
    from fastapi import FastAPI, HTTPException
    from tabular_prediction import predict_tabular

    api = FastAPI()

    @api.post("/predict")
    def predict(payload: dict):
        try:
            return predict_tabular(model, device, payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return api


# ## Host Kumo Tabular

# Load the pretrained weights once onto each L4. The server scales to zero when
# idle and the Modal proxy authenticates requests. Each POST supplies `context`
# rows, their `labels` in the same order, and the unlabeled `query` rows. The
# response includes one prediction per query row in input order.


@app.server(
    image=image.add_local_python_source("kumo_tabular"),
    gpu="L4",
    port=PORT,
    routing_region="us-west",
    min_containers=0,
    target_concurrency=1,
    max_concurrency=1,
    startup_timeout=120,
    exit_grace_period=10,
)
class TFMEndpoint:
    @modal.enter()
    def start(self):
        from threading import Thread

        import uvicorn
        from sdm.models import KumoTabular

        device = "cuda"
        model = KumoTabular(size=MODEL_SIZE, device=device)
        api = prediction_api(model, device)
        self.server = uvicorn.Server(uvicorn.Config(api, host="0.0.0.0", port=PORT))
        self.thread = Thread(target=self.server.run, daemon=True)
        self.thread.start()

    @modal.exit()
    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=10)


# ## Send labeled and unlabeled rows

# The client pulls the public [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/)
# CSV and samples eight labeled context rows and two disjoint query rows per
# species. It sends the query measurements and keeps their species labels
# locally to check the response.


def penguin_request():
    by_species = defaultdict(list)
    with urlopen(DATA_URL, timeout=30) as response:
        for row in csv.DictReader(io.TextIOWrapper(response, encoding="utf-8")):
            if all(row[column] not in ("", "NA") for column in FEATURES):
                by_species[row["species"]].append(row)

    context, query = [], []
    rng = random.Random(42)
    for rows in by_species.values():
        rng.shuffle(rows)
        context.extend(rows[:8])
        query.extend(rows[8:10])

    payload = {
        "task": "classification",
        "context": [
            {column: float(row[column]) for column in FEATURES} for row in context
        ],
        "labels": [row["species"] for row in context],
        "query": [{column: float(row[column]) for column in FEATURES} for row in query],
    }

    return payload, [row["species"] for row in query]


def predict_penguins(url):
    payload, expected = penguin_request()
    # `modal curl` uses the local Modal credentials for this demo. A request
    # can receive a 503 until the first replica starts, so retry during startup.
    endpoint = f"{url.rstrip('/')}/predict"
    print(
        f"POST {endpoint} with {len(payload['context'])} context rows and {len(expected)} query rows",
        flush=True,
    )
    response = subprocess.run(
        [
            sys.executable,
            "-m",
            "modal",
            "curl",
            "--silent",
            "--show-error",
            "--fail",
            "--retry",
            "60",
            "--retry-delay",
            "2",
            "--retry-max-time",
            "120",
            "--max-time",
            "60",
            "--json",
            json.dumps(payload),
            endpoint,
        ],
        capture_output=True,
        text=True,
    )
    if response.returncode:
        raise SystemExit(
            response.stderr.strip()
            or f"Request failed with exit code {response.returncode}"
        )
    result = json.loads(response.stdout)
    for actual, prediction, probabilities in zip(
        expected, result["predictions"], result["probabilities"], strict=True
    ):
        probability = probabilities[result["classes"].index(prediction)]
        print(f"Predicted {prediction:9} ({probability:6.1%})  actual {actual}")


# ## Try a temporary server or deploy it

# `modal run` starts a temporary Server and sends the request over HTTP.
# Deploy the script to keep a stable URL, then pass the printed URL to the
# same client. The client uses the Modal SDK and the local `curl` binary.
#
# ```bash
# modal run 05_inference/tfm-inference/tfm_endpoint.py
# modal deploy 05_inference/tfm-inference/tfm_endpoint.py
# export TFM_URL="https://<your-server>.us-west.modal.direct"
# python 05_inference/tfm-inference/tfm_endpoint.py "$TFM_URL"
# ```
#
# An external client can POST the same JSON to `$TFM_URL/predict` using the
# `Modal-Key` and `Modal-Secret` headers from a
# [Modal Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth).
#
# ```bash
# curl --fail-with-body --retry 15 --retry-delay 2 "$TFM_URL/predict" \
#   -H "Modal-Key: $MODAL_PROXY_TOKEN_ID" \
#   -H "Modal-Secret: $MODAL_PROXY_TOKEN_SECRET" \
#   --json '{
#     "task": "classification",
#     "context": [
#       {"bill_length_mm": 39.1, "bill_depth_mm": 18.7, "flipper_length_mm": 181},
#       {"bill_length_mm": 46.1, "bill_depth_mm": 13.2, "flipper_length_mm": 211}
#     ],
#     "labels": ["Adelie", "Gentoo"],
#     "query": [{"bill_length_mm": 46.5, "bill_depth_mm": 14.2, "flipper_length_mm": 216}]
#   }'
# ```


@app.local_entrypoint()
def main():
    predict_penguins(TFMEndpoint.get_url())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict penguin species using a deployed TFM Server"
    )
    parser.add_argument("url", help="Base URL of the deployed TFM Server")
    predict_penguins(parser.parse_args().url)
