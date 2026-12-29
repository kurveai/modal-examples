# ---
# cmd: ["modal", "run", "05_inference/tfm-inference/tabicl_inference.py"]
# ---

# # Serve TabICLv2 for tabular prediction

# [TabICLv2](https://github.com/soda-inria/tabicl) predicts targets for new rows
# using labeled rows supplied with each request. This example uses the
# `structured-data-models` implementation and the published TabICLv2 weights for
# classification and regression.

import json

import modal

app = modal.App("example-tabicl")


def download_weights():
    from huggingface_hub import snapshot_download

    snapshot_download(
        "jingang/TabICL",
        allow_patterns=[
            "tabicl-classifier-v2-20260212.ckpt",
            "tabicl-regressor-v2-20260212.ckpt",
        ],
    )


# Download the two checkpoints into the image. Load them onto a GPU once per
# container so warm requests can reuse the model.

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.11.0", "structured-data-models==0.4.0", "fastapi[standard]"
    )
    .env({"HF_HOME": "/tabicl-cache"})
    .run_function(download_weights)
    .env({"HF_HUB_OFFLINE": "1"})
    .add_local_python_source("tabular_prediction")
)


@app.cls(image=image, gpu="L4", scaledown_window=60)
class TabICL:
    @modal.enter()
    def load(self):
        from sdm.models import TabICLv2

        self.device = "cuda"
        self.model = TabICLv2(device=self.device)

    @modal.method()
    def predict(self, payload: dict):
        from tabular_prediction import predict_tabular

        return predict_tabular(self.model, self.device, payload)

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def predict_web(self, payload: dict):
        from fastapi import HTTPException
        from tabular_prediction import predict_tabular

        try:
            return predict_tabular(self.model, self.device, payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


# ## Run both prediction tasks

# The demo uses synthetic parcel data to predict shipping speed and delivery
# time. Supply `labels` in context row order and use the same feature columns in
# the context and query. Classification returns labels and class probabilities.
# Regression returns each query row's predicted median.
#
# ```bash
# modal run 05_inference/tfm-inference/tabicl_inference.py
# ```


@app.local_entrypoint()
def main():
    context = [
        {"distance_km": 4, "service": "express"},
        {"distance_km": 12, "service": "express"},
        {"distance_km": 20, "service": "standard"},
        {"distance_km": 35, "service": "standard"},
        {"distance_km": 50, "service": "standard"},
        {"distance_km": 65, "service": "express"},
    ]
    query = [{"distance_km": 15, "service": "express"}]
    model = TabICL()
    for task, labels in (
        ("classification", ["fast", "fast", "slow", "slow", "slow", "fast"]),
        ("regression", [3, 5, 24, 29, 35, 12]),
    ):
        result = model.predict.remote(
            {"task": task, "context": context, "query": query, "labels": labels}
        )
        assert len(result["predictions"]) == len(query)
        print(task, json.dumps(result, indent=2, allow_nan=False))


# ## Deploy the HTTP endpoint

# Deploy the app and POST the same JSON payload to the URL that Modal prints.
# Use the `Modal-Key` and `Modal-Secret` headers from a
# [Modal Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth).
#
# ```bash
# modal deploy 05_inference/tfm-inference/tabicl_inference.py
# ```
