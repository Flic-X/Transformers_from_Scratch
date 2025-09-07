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
    model_folder = config["model_folder"]
    modeL_basename = config["model_basename"]
    model_filename = f"{modeL_basename}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)


