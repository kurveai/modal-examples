# ---
# cmd: ["modal", "run", "06_training/tfm-finetuning/finetune_tabular.py"]
# ---

# # Fine-tune Kumo Tabular and TabICLv2 on a labeled CSV

# [Kumo Tabular and TabICLv2](https://nvidia.github.io/structured-data-models/finetuning.html)
# can make predictions from labeled context rows. Fine-tuning updates their
# pretrained weights using separate query rows to compute the training loss.
# This example compares a fine-tuned classifier with its pretrained baseline on
# the same held-out test rows. By default it predicts sex in the public
# [Palmer Penguins dataset](https://allisonhorst.github.io/palmerpenguins/)
# from bill and flipper measurements and body mass.

import io
import json
from pathlib import Path
from urllib.request import urlopen
from uuid import uuid4

import modal

app = modal.App("example-tfm-finetuning")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch==2.11.0", "structured-data-models==0.4.0", "pandas", "scikit-learn"
)
CHECKPOINTS = Path("/checkpoints")
VOLUME_NAME = "tfm-finetuning-checkpoints"
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
PENGUINS_URL = "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
PENGUIN_FEATURES = "bill_length_mm,bill_depth_mm,flipper_length_mm,body_mass_g"
SEED = 42


def load_classifier(model_name, device, *, pretrained=True):
    from sdm.models import KumoTabular, TabICLv2

    if model_name == "kumo-tabular":
        return KumoTabular(
            task="classification", size="small", pretrained=pretrained, device=device
        )
    if model_name == "tabicl":
        return TabICLv2(task="classification", pretrained=pretrained, device=device)
    raise ValueError("model must be kumo-tabular or tabicl")


def evaluate(model, features, targets, context, query):
    import torch
    import torch.nn.functional as F
    from sdm.evaluation import to_class_indices

    model.eval()
    with torch.inference_mode():
        output = model(
            x_context=features[context],
            y_context=targets[context],
            x_query=features[query],
            num_estimators=4,
            generator=torch.Generator(device=features.device).manual_seed(SEED),
        )
        probabilities, labels = to_class_indices(output, targets[query])
        return {
            "accuracy": (probabilities.argmax(dim=-1) == labels).float().mean().item(),
            "log_loss": F.nll_loss(probabilities.clamp_min(1e-12).log(), labels).item(),
        }


# ## Split the data and establish a baseline

# Send the CSV to a Modal Function on an L4. Make stratified training, validation,
# and test splits. Validation picks the fine-tuned checkpoint and the test split
# measures it against the starting model. Both evaluations use the training
# split as labeled context.


@app.function(image=image, gpu="L4", timeout=20 * 60, volumes={CHECKPOINTS: volume})
def finetune(csv_data, target, columns, model_name, steps, learning_rate):
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from sdm import TableTensor
    from sdm.evaluation import to_class_indices
    from sdm.processing import Identity
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(io.BytesIO(csv_data))
    if target not in df:
        raise ValueError(f"target column {target!r} is missing from the CSV")
    df = df.dropna(subset=[target])
    columns = columns or [column for column in df if column != target]
    if not columns or target in columns or len(set(columns)) != len(columns):
        raise ValueError("feature columns must be distinct and must exclude the target")
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"missing feature columns: {', '.join(sorted(missing))}")

    label_ids, classes = pd.factorize(df[target], sort=True)
    # Both checkpoints have ten native classification outputs.
    if not 2 <= len(classes) <= 10:
        raise ValueError("this example supports classification with 2 to 10 classes")

    train_rows, held_out = train_test_split(
        list(range(len(df))), test_size=0.4, stratify=label_ids, random_state=SEED
    )
    validation_rows, test_rows = train_test_split(
        held_out, test_size=0.5, stratify=label_ids[held_out], random_state=SEED
    )

    device = "cuda"
    train = torch.tensor(train_rows, device=device)
    validation = torch.tensor(validation_rows, device=device)
    test = torch.tensor(test_rows, device=device)
    labels = torch.tensor(label_ids, device=device)
    targets = TableTensor.from_tensor(labels.unsqueeze(-1))
    frame = df[columns].copy()
    stypes = {}
    for column in columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            stypes[column] = "numerical"
        else:
            frame[column] = frame[column].astype("string")
            stypes[column] = "categorical"
    features = TableTensor.from_pandas(frame, stypes=stypes, device=device)

    model = load_classifier(model_name, device)
    pretrained_test = evaluate(model, features, targets, train, test)
    print(
        f"Split {len(train)} training / {len(validation)} validation / {len(test)} test rows"
    )

    # ## Fine-tune on disjoint context and query rows

    # Use the model's preprocessing recipe and take raw logits for the loss.
    # Each step reserves one context example of every class, then samples the
    # remaining context and query rows without replacement.
    recipe = model.default_recipe()
    recipe.output = Identity()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    generator = torch.Generator(device=device).manual_seed(SEED)
    rows_by_class = [train[labels[train] == index] for index in range(len(classes))]
    if any(len(rows) == 0 for rows in rows_by_class) or len(train) <= len(classes):
        raise ValueError(
            "training split needs every class and at least one extra query row"
        )
    context_size = min(128, max(len(classes), len(train) - 32))
    best_loss = float("inf")
    best_state = None

    model.train()
    for step in range(1, steps + 1):
        anchors = torch.stack(
            [
                rows[torch.randint(len(rows), (), device=device, generator=generator)]
                for rows in rows_by_class
            ]
        )
        remaining = train[
            torch.randperm(len(train), device=device, generator=generator)
        ]
        remaining = remaining[~torch.isin(remaining, anchors)]
        extra_context = context_size - len(anchors)
        context = torch.cat([anchors, remaining[:extra_context]])
        query = remaining[extra_context : extra_context + 32]

        optimizer.zero_grad(set_to_none=True)
        output = model(
            x_context=features[context],
            y_context=targets[context],
            x_query=features[query],
            num_estimators=1,
            recipe=recipe,
            generator=generator,
        )[0]
        logits, query_labels = to_class_indices(output, targets[query])
        loss = F.cross_entropy(logits, query_labels)
        loss.backward()
        optimizer.step()

        if step % 5 == 0 or step == steps:
            metrics = evaluate(model, features, targets, train, validation)
            print(
                f"Step {step:3d}  train loss {loss.item():.4f}  validation log loss {metrics['log_loss']:.4f}"
            )
            if metrics["log_loss"] < best_loss:
                best_loss = metrics["log_loss"]
                best_state = {
                    name: tensor.detach().to("cpu", copy=True)
                    for name, tensor in model.state_dict().items()
                }
            model.train()

    if best_state is None:
        raise RuntimeError("fine-tuning did not produce a finite validation loss")
    model.load_state_dict(best_state)
    finetuned_test = evaluate(model, features, targets, train, test)
    results = {"pretrained": pretrained_test, "finetuned": finetuned_test}

    checkpoint_path = Path(model_name) / uuid4().hex / "classifier.pt"
    (CHECKPOINTS / checkpoint_path).parent.mkdir(parents=True)
    torch.save(
        {
            "state_dict": best_state,
            "model": model_name,
            "target": target,
            "columns": columns,
            "stypes": stypes,
            "classes": classes.tolist(),
            "test_metrics": results,
        },
        CHECKPOINTS / checkpoint_path,
    )
    volume.commit()
    return {"checkpoint": str(checkpoint_path), **results}


# ## Run with public or custom data

# Run either model from the repository root. `--steps` defaults to 30.
#
# ```bash
# modal run 06_training/tfm-finetuning/finetune_tabular.py --model kumo-tabular
# modal run 06_training/tfm-finetuning/finetune_tabular.py --model tabicl
# ```
#
# For a custom CSV, specify `--target`. By default, all other columns become
# features. Use `--feature-columns` to select columns available at prediction
# time and omit identifiers or fields derived from the target.
#
# ```bash
# modal run 06_training/tfm-finetuning/finetune_tabular.py \
#   --model tabicl --csv-path ./my-data.csv --target outcome \
#   --feature-columns age,plan,months_active
# ```


@app.local_entrypoint()
def main(
    model: str = "kumo-tabular",
    csv_path: str = "",
    target: str = "sex",
    feature_columns: str = "",
    steps: int = 30,
    learning_rate: float = 1e-5,
):
    if model not in ("kumo-tabular", "tabicl"):
        raise ValueError("model must be kumo-tabular or tabicl")
    if steps < 1 or not 0 < learning_rate < float("inf"):
        raise ValueError("steps and learning rate must be positive")
    if csv_path:
        csv_data = Path(csv_path).read_bytes()
    else:
        with urlopen(PENGUINS_URL, timeout=30) as response:
            csv_data = response.read()
        feature_columns = feature_columns or PENGUIN_FEATURES
    columns = (
        [column.strip() for column in feature_columns.split(",")]
        if feature_columns
        else []
    )

    result = finetune.remote(csv_data, target, columns, model, steps, learning_rate)
    print(json.dumps(result, indent=2, allow_nan=False))
    print("To download the checkpoint, run")
    print(
        f"  modal volume get {VOLUME_NAME} {result['checkpoint']} ./{model}-classifier.pt"
    )


# The checkpoint contains the model weights, feature schema, and class names.
# To use it, load it with `torch.load(path, map_location="cpu", weights_only=True)`,
# initialize the matching classifier with `load_classifier(..., pretrained=False)`,
# then call `load_state_dict(checkpoint["state_dict"])` and `eval()`. Supply
# labeled context rows at prediction time, as in the pretrained example.
