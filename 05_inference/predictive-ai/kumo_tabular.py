# ---
# cmd: ["modal", "run", "05_inference/predictive-ai/kumo_tabular.py"]
# ---

# # Serve Kumo Tabular for classification and regression

# [NVIDIA Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular) predicts
# missing targets in tabular data using labeled rows as context. Each request
# supplies its own examples, so the same pretrained model can predict different
# targets without a training job. The weights are released under OpenMDW 1.1.

import json
from sys import float_info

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
)


def is_number(value):
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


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
        return self._predict(payload)

    def _predict(self, payload: dict):
        import pyarrow as pa
        import torch
        from sdm import TableTensor

        task = payload.get("task", "classification")
        context, query, labels = (
            payload.get(key) for key in ("context", "query", "labels")
        )
        if task not in ("classification", "regression"):
            raise ValueError("task must be classification or regression")
        if (
            not isinstance(context, list)
            or not isinstance(query, list)
            or not context
            or not query
        ):
            raise ValueError("context and query must be nonempty lists of rows")
        if not isinstance(labels, list) or len(labels) != len(context):
            raise ValueError("provide one label per context row")

        rows = context + query
        if not isinstance(rows[0], dict) or not rows[0]:
            raise ValueError("rows must be objects with at least one feature")
        columns = rows[0].keys()
        if any(not isinstance(row, dict) or row.keys() != columns for row in rows):
            raise ValueError("all rows must have the same feature columns")

        # Convert context and query together so categorical features use the
        # same encoding, including categories seen only in the query.
        arrays, stypes = {}, {}
        for column in columns:
            values = [row[column] for row in rows]
            if all(value is None or is_number(value) for value in values):
                arrays[column] = pa.array(values, type=pa.float64())
                stypes[column] = "numerical"
            elif all(value is None or isinstance(value, str) for value in values):
                arrays[column] = pa.array(values, type=pa.string())
                stypes[column] = "categorical"
            else:
                raise ValueError(
                    f"feature {column!r} must contain only numbers or only strings, plus nulls"
                )
        features = TableTensor.from_arrow(
            pa.table(arrays), stypes=stypes, device=self.device
        )

        if task == "classification":
            if not all(type(label) in (str, int) for label in labels):
                raise ValueError("classification labels must be strings or integers")
            class_ids = {
                label: index for index, label in enumerate(dict.fromkeys(labels))
            }
            if len(class_ids) < 2:
                raise ValueError(
                    "classification requires at least two classes in the context"
                )
            targets = torch.tensor(
                [class_ids[label] for label in labels], device=self.device
            )
        else:
            if not all(is_number(label) for label in labels):
                raise ValueError("regression labels must be finite numbers")
            targets = torch.tensor(labels, dtype=torch.float32, device=self.device)
            if not torch.isfinite(targets).all():
                raise ValueError("regression labels must fit in float32")

        with torch.inference_mode():
            output = self.model(
                x_context=features[: len(context)],
                y_context=TableTensor.from_tensor(targets.unsqueeze(-1)),
                x_query=features[len(context) :],
                num_estimators=4,
                generator=torch.Generator(device=self.device).manual_seed(0),
            )

        if task == "regression":
            return {"predictions": output["q500"].numerical.squeeze(-1).cpu().tolist()}

        labels_by_id = list(class_ids)
        classes = [labels_by_id[int(name)] for name in output.numerical_columns]
        return {
            "predictions": [
                classes[index] for index in output.numerical.argmax(dim=-1).tolist()
            ],
            "classes": classes,
            "probabilities": output.numerical.cpu().tolist(),
        }

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def predict_web(self, payload: dict):
        from fastapi import HTTPException

        try:
            return self._predict(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


# ## Try it on Modal

# Run the example from the repository root to predict whether a bike rental
# shop will have a busy day and estimate how many bikes it will rent. Both
# predictions use the same synthetic weather observations as context.
#
# ```bash
# modal run 05_inference/predictive-ai/kumo_tabular.py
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
# modal deploy 05_inference/predictive-ai/kumo_tabular.py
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
