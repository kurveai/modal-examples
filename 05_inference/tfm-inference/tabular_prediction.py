from sys import float_info


def is_number(value):
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def predict_tabular(model, device, payload: dict):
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
    features = TableTensor.from_arrow(pa.table(arrays), stypes=stypes, device=device)

    if task == "classification":
        if not all(type(label) in (str, int) for label in labels):
            raise ValueError("classification labels must be strings or integers")
        class_ids = {label: index for index, label in enumerate(dict.fromkeys(labels))}
        if len(class_ids) < 2:
            raise ValueError(
                "classification requires at least two classes in the context"
            )
        targets = torch.tensor([class_ids[label] for label in labels], device=device)
    else:
        if not all(is_number(label) for label in labels):
            raise ValueError("regression labels must be finite numbers")
        targets = torch.tensor(labels, dtype=torch.float32, device=device)
        if not torch.isfinite(targets).all():
            raise ValueError("regression labels must fit in float32")

    with torch.inference_mode():
        output = model(
            x_context=features[: len(context)],
            y_context=TableTensor.from_tensor(targets.unsqueeze(-1)),
            x_query=features[len(context) :],
            num_estimators=4,
            generator=torch.Generator(device=device).manual_seed(0),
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
