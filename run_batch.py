import sys
import traceback
import subprocess
from pathlib import Path
import yaml
from argparse import ArgumentParser

from affectembed.utils import get_sorted_checkpoints, build_run_name


def get_pretrained_path(config, config_path, pt_names):
    save_dir = config["training"]["model_dir"]
    config_tags = config_path.stem.split("_")
    config_fold = config_tags[-1]
    config_ds = config_tags[0]
    for name in pt_names:
        if config_fold in name and config_ds in name:
            return Path(f"{save_dir}") / name
    assert False, f"Config {config_path.stem} has no associated pretrianed model!"


def parse_args(args):
    parser = ArgumentParser(prog="run_batch")
    parser.add_argument("mode")
    parser.add_argument("-p", "--prefix", type=str, default="")
    parser.add_argument("-s", "--suffix", type=str, default="")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--pretrain-name", type=str)
    parsed_args = parser.parse_args(args)

    return parsed_args

args = sys.argv[1:]
parsed_args = parse_args(args)
configs_path = Path("/root/affectembed/affectembed/configs")

if parsed_args.mode == "pretrain":
    datasets = parsed_args.datasets
    for dataset in datasets:
        pattern = f"{parsed_args.prefix}{dataset}_pretrain*.yml"
        fold_configs = list(configs_path.absolute().glob(pattern))
        for fold_config_path in fold_configs:
            config_tags = fold_config_path.stem.split("_")
            fold_num = config_tags[-1]
            run_name = f"{parsed_args.prefix}{fold_num}"
            run_args = [
                "python", 
                "-m", "affectembed.train",
                "pretrain",
                "-n", run_name,
                "-c", str(fold_config_path)
            ]
            # print(" ".join(run_args))
            try:
                subprocess.run(run_args, capture_output=False, text=True)
            except Exception as e:
                traceback.print_exc()
                continue
elif parsed_args.mode == "finetune":
    datasets = parsed_args.datasets
    for dataset in datasets:
        pattern = f"{parsed_args.prefix}{dataset}_finetune*.yml"
        fold_configs = list(configs_path.absolute().glob(pattern))
        for fold_config_path in fold_configs:
            with open(fold_config_path, "r") as fh:
                fold_config = yaml.safe_load(fh)
            fold_num = fold_config_path.stem.split("_")[-1]

            if parsed_args.pretrain_name is None:
                fold_config_path_pt = fold_config_path.parent / f"{parsed_args.prefix}{dataset}_pretrain_{fold_num}.yml"
                with open(fold_config_path_pt, "r") as fh:
                    fold_config_pt = yaml.safe_load(fh)
                
                pretrain_name = build_run_name(fold_config_pt, prefix=f"{parsed_args.prefix}{fold_num}.pretrain")
            else:
                pretrain_name = parsed_args.pretrain_name
                
            save_dir = fold_config["training"]["model_dir"]
            pretrained_path = Path(f"{save_dir}") / pretrain_name
            run_name = f"{parsed_args.prefix}{fold_num}"
            run_name_no_grl = f"{run_name}_no.grl{parsed_args.suffix}"
            run_name_with_grl = f"{run_name}_with.grl{parsed_args.suffix}"
            grl_warmup = fold_config["training"]["grad_reversal_warmup"]
            no_grl_epoch = grl_warmup
            checkpoints = get_sorted_checkpoints(pretrained_path)
            with_grl_epoch = fold_config["training"]["epochs"] - 1
            for c in checkpoints:
                epoch = int(c.stem.split("_")[1])
                if epoch > grl_warmup:
                    with_grl_epoch = epoch
                    break

            run_args_no_grl = [
                "python", 
                "-m", "affectembed.train",
                "finetune",
                "-n", run_name_no_grl,
                "-p", str(pretrained_path),
                "-c", str(fold_config_path),
                "-e", str(no_grl_epoch)
            ]
            run_args_with_grl = [
                "python", 
                "-m", "affectembed.train",
                "finetune",
                "-n", run_name_with_grl,
                "-p", str(pretrained_path),
                "-c", str(fold_config_path),
                "-e", str(with_grl_epoch)
            ]
            # print(" ".join(run_args_with_grl))
            # print(" ".join(run_args_no_grl))
            try:
                subprocess.run(run_args_with_grl, capture_output=False, text=True)
                subprocess.run(run_args_no_grl, capture_output=False, text=True)
            except Exception as e:
                traceback.print_exc()
                continue
