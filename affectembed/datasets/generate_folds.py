import sys
import yaml
import pandas as pd
from math import ceil
from pathlib import Path

import argparse
from argparse import ArgumentParser


def update_config(config, updates):
    """Only update the keys in updates
    """
    for k, v in updates.items():
        if isinstance(v, dict):
            update_config(config[k], v)
        else:
            assert k in config.keys(), f"Key {k} not found in config!"
            config[k] = v
                
        
def parse_args(args):
    parser = ArgumentParser(prog="generate_folds")
    parser.add_argument("csv_path")
    parser.add_argument("--leave-speaker-out", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("-n", "--num-folds", type=int, default=3)
    parsed_args = parser.parse_args(args)

    return parsed_args

def create_gender_folds(filepath):
    df = pd.read_csv(filepath)
    train_df = df[df["speaker_id"] % 2 == 0] # even numbers are male
    val_df = df.drop(train_df.index)

def create_lso_folds(filepath, val_pct):
    ds_name = filepath.stem
    df = pd.read_csv(filepath)
    all_speakers = list(df["speaker_id"].unique())
    val_num = ceil(val_pct * len(all_speakers))
    print(f"--------------Creating train and val CSVs for fold {i}------------------")
    all_set = set(all_speakers)
    val_set = set(all_speakers[i*val_num: (i*val_num) + val_num])
    train_set = list(all_set - val_set)
    val_set = list(val_set)
    assert len(val_set) == val_num, f"Val set has only {len(val_set)} elements!"

    print(f"{train_set=}")
    print(f"{val_set=}")

    val_df = df[df["speaker_id"].isin(val_set)]
    train_df = df[df["speaker_id"].isin(train_set)]
    val_csv_path = filepath.parent / f"{ds_name}_val_fold{i}.csv"
    train_csv_path = filepath.parent / f"{ds_name}_train_fold{i}.csv"
    pretrain_save_path = f"configs/{ds_name}_pretrain_fold{i}.yml"
    finetune_save_path = f"configs/{ds_name}_finetune_fold{i}.yml"

    val_df.to_csv(
        val_csv_path,
        index=False
    )
    train_df.to_csv(
        train_csv_path,
        index=False
    )

    pretrain_config_path = "configs/config_pretrain.yml"
    finetune_config_path = "configs/config_finetune.yml"
    with open(pretrain_config_path, "r") as fh:
        pretrain_config = yaml.safe_load(fh)
    with open(finetune_config_path, "r") as fh:
        finetune_config = yaml.safe_load(fh)



    ret_vals = {
        "pretrain_config": pretrain_config, 
        "finetune_config": finetune_config,
        "pretrain_save_path": pretrain_save_path,
        "finetune_save_path ": finetune_save_path,
        "train_csv_path": train_csv_path,
        "val_csv_path": val_csv_path
    }
    return ret_vals


def  create_folds(filepath, val_pct):
    df = pd.read_csv(filepath).sample(frac=1)
    # val_df = df.head(int(len(df) * val_pct))
    # train_df = df.drop(val_df.index)

    # ds_name = filepath.stem
    # val_csv_path = filepath.parent / f"no.lso.{ds_name}_val_fold{i}.csv"
    # train_csv_path = filepath.parent / f"no.lso.{ds_name}_train_fold{i}.csv"
    # pretrain_save_path = f"configs/no.lso.{ds_name}_pretrain_fold{i}.yml"
    # finetune_save_path = f"configs/no.lso.{ds_name}_finetune_fold{i}.yml"

    #####################################################################
    # RAVDESS gender lso  ###############################################
    train_df = df[df["speaker_id"] % 2 == 0] # even numbers are male
    val_df = df.drop(train_df.index)
    val_csv_path = filepath.parent / f"gender.lso.{ds_name}_val_fold{i}.csv"
    train_csv_path = filepath.parent / f"gender.lso.{ds_name}_train_fold{i}.csv"
    pretrain_save_path = f"configs/gender.lso.{ds_name}_pretrain_fold{i}.yml"
    finetune_save_path = f"configs/gender.lso.{ds_name}_finetune_fold{i}.yml"
    #####################################################################
    val_df.to_csv(
        val_csv_path,
        index=False
    )
    train_df.to_csv(
        train_csv_path,
        index=False
    )

    pretrain_config_path = "configs/config_pretrain.yml"
    finetune_config_path = "configs/config_finetune.yml"
    with open(pretrain_config_path, "r") as fh:
        pretrain_config = yaml.safe_load(fh)
    with open(finetune_config_path, "r") as fh:
        finetune_config = yaml.safe_load(fh)



    ret_vals = {
        "pretrain_config": pretrain_config, 
        "finetune_config": finetune_config,
        "pretrain_save_path": pretrain_save_path,
        "finetune_save_path": finetune_save_path,
        "train_csv_path": train_csv_path,
        "val_csv_path": val_csv_path
    }
    return ret_vals
    

args = sys.argv[1:]
parsed_args = parse_args(args)

filepath = Path(parsed_args.csv_path)
num_folds = parsed_args.num_folds
val_pct = 0.15


for i in range(num_folds):

    ds_name = filepath.stem

    if parsed_args.leave_speaker_out:
        fold_info = create_lso_folds(filepath, val_pct)
    else:
        fold_info = create_folds(filepath, val_pct)
        
    pretrain_config    = fold_info["pretrain_config"]
    finetune_config    = fold_info["finetune_config"]
    pretrain_save_path = fold_info["pretrain_save_path"]
    finetune_save_path = fold_info["finetune_save_path"]
    train_csv_path     = fold_info["train_csv_path"]
    val_csv_path       = fold_info["val_csv_path"]

    pretrain_updates = {
        "training": {
            "dataset": ds_name
        },
        "datasets": {
            ds_name: {
                "manifest": str(train_csv_path.name),
                "vis_manifest": str(train_csv_path.name)
            }
            
        }
    }
    finetune_updates = {
        "training": {
            "dataset": ds_name
        },
        "datasets": {
            ds_name: {
                "manifest": str(val_csv_path.name),
                "vis_manifest": str(train_csv_path.name)
            }
            
        }
    }
    update_config(pretrain_config, pretrain_updates)
    update_config(finetune_config, finetune_updates)

    with open(pretrain_save_path, "w") as fh:
        yaml.dump(pretrain_config, fh)
    with open(finetune_save_path, "w") as fh:
        yaml.dump(finetune_config, fh)
    print(f"--------------done------------------")




