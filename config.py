from pathlib import Path

def get_config():
    return {
        "batch_size": 32,                     
        "num_epochs": 15,                     
        "lr": 10**-4,
        "seq_len": 128,                       
        "d_model": 256,                       
        "datasource": "Helsinki-NLP/opus-100",
        "lang_src": "en",                     
        "lang_tgt": "hi",                     
        "model_folder": "weights",
        "model_basename": "tmodel_",
        "preload": None,
        "tokenizer_field": "tokenizer_{0}.json",
        "experiment_name": "runs/tmodel"
    }

def get_weights_file_path(config, epoch: str):
    """
    Returns path to checkpoint for a specific epoch.
    Example: weights/tmodel_10.pt
    """
    model_folder = config["model_folder"]
    model_basename = config["model_basename"]   # fixed typo (modeL_basename → model_basename)
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)

def latest_weights_file_path(config):
    """
    Returns the most recent checkpoint from weights/ folder.
    If none exists, returns None.
    """
    from pathlib import Path
    import os

    model_folder = Path(config["model_folder"])
    model_basename = config["model_basename"]

    if not model_folder.exists():
        return None

    weight_files = list(model_folder.glob(f"{model_basename}*.pt"))
    if len(weight_files) == 0:
        return None

    latest_file = max(weight_files, key=os.path.getctime)
    return str(latest_file)
