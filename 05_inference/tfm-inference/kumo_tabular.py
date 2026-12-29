# ---
# cmd: ["modal", "run", "05_inference/tfm-inference/kumo_tabular.py"]
# ---

# # Serve Kumo Tabular for classification and regression

# [NVIDIA Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular) predicts
# missing targets in tabular data using labeled rows as context. Each request
# supplies its own examples, so the same pretrained model can predict different
# targets without a training job. The weights are released under OpenMDW 1.1.

import json

import modal

app = modal.App("example-kumo-tabular")
MODEL_ID = "nvidia/Kumo-Tabular"
MODEL_REVISION = "v1.0.1"
MODEL_SIZE = "small"

# ## Cache the weights at build time

# The image includes the small classifier and regressor checkpoints. Modal
# loads both into GPU memory once per container with `@modal.enter`.


def download_weights():
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=["config.json", f"{MODEL_SIZE}/*.pt"],
    )


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.11.0", "structured-data-models==0.4.0", "fastapi[standard]"
    )
    .env({"HF_HOME": "/kumo-cache"})
    .run_function(download_weights)
    .env({"HF_HUB_OFFLINE": "1"})
    .add_local_python_source("tabular_prediction")
)


# ## Predict from labeled context

# Send `context` and `query` as lists of feature rows with matching column
# names, and `labels` in the same order as the context rows. Use numbers for
# numerical features, strings for categorical features, and `null` for missing
# feature values. Classification takes string or integer labels from at least
# two classes. Regression takes numerical labels and returns the median of the
# predicted distribution. All predictions follow query row order.


@app.cls(image=image, gpu="L4", scaledown_window=60)
class KumoTabular:
    @modal.enter()
    def load(self):
        from sdm.models import KumoTabular

        self.device = "cuda"
        self.model = KumoTabular(size=MODEL_SIZE, device=self.device)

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


# ## Try it on Modal

# Run the example from the repository root to predict whether a bike rental
# shop will have a busy day and estimate how many bikes it will rent. Both
# predictions use the same synthetic weather observations as context.
#
# ```bash
# modal run 05_inference/tfm-inference/kumo_tabular.py
# ```


@app.local_entrypoint()
def main():
    context = [
        {"temperature_c": 12, "weather": "rain"},
        {"temperature_c": 15, "weather": "rain"},
        {"temperature_c": 17, "weather": "cloudy"},
        {"temperature_c": 20, "weather": "cloudy"},
        {"temperature_c": 23, "weather": "sunny"},
        {"temperature_c": 26, "weather": "sunny"},
    ]
    query = [
        {"temperature_c": 24, "weather": "sunny"},
        {"temperature_c": 14, "weather": "rain"},
    ]
    model = KumoTabular()
    for task, labels in (
        ("classification", ["quiet", "quiet", "quiet", "busy", "busy", "busy"]),
        ("regression", [12, 16, 24, 37, 55, 64]),
    ):
        result = model.predict.remote(
            {"task": task, "context": context, "query": query, "labels": labels}
        )
        assert len(result["predictions"]) == len(query)
        print(task, json.dumps(result, indent=2, allow_nan=False))


# ## Deploy the HTTP endpoint

# Deploy the app and copy the URL that Modal prints. Create a
# [Modal Proxy Token](https://modal.com/docs/guide/webhook-proxy-auth) and set
# `MODAL_PROXY_TOKEN_ID` and `MODAL_PROXY_TOKEN_SECRET` to its credentials.
#
# ```bash
# modal deploy 05_inference/tfm-inference/kumo_tabular.py
# export KUMO_URL="https://<your-endpoint>.modal.run"
# curl --fail-with-body "$KUMO_URL" \
#   -H "Modal-Key: $MODAL_PROXY_TOKEN_ID" \
#   -H "Modal-Secret: $MODAL_PROXY_TOKEN_SECRET" \
#   -H 'Content-Type: application/json' \
#   --data-binary @- <<'JSON'
# {
#   "task": "classification",
#   "context": [
#     {"temperature_c": 12, "weather": "rain"},
#     {"temperature_c": 15, "weather": "rain"},
#     {"temperature_c": 20, "weather": "cloudy"},
#     {"temperature_c": 23, "weather": "sunny"}
#   ],
#   "labels": ["quiet", "quiet", "busy", "busy"],
#   "query": [{"temperature_c": 24, "weather": "sunny"}]
# }
# JSON
# ```

# The `classes` list gives the column order for each row in `probabilities`.
