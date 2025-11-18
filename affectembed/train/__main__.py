import sys
import torch
import random
import numpy as np
from argparse import ArgumentParser

from affectembed import get_default_config, get_config
from affectembed.visualise import save_visualisation
from affectembed.train.pretrain import start_pretrain
from affectembed.train.finetune import start_finetune
from affectembed.utils import get_backbone

seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)


def parse_args(args):
    parser = ArgumentParser(prog="affectembed.train")
    parser.add_argument("mode")
    parser.add_argument("-n", "--name")
    parser.add_argument("-p", "--pretrained_name")
    parser.add_argument("-e", "--epoch")
    parser.add_argument("-c", "--config")
    parsed_args = parser.parse_args(args)


    if parsed_args.mode == "finetune" or parsed_args.name == "pretrian":
        if parsed_args.name is None:
            assert False, "Must provide `name` when running training"

    if parsed_args.mode == "visualise" and parsed_args.pretrained_name is None:
        assert False, f"Must provide `pretrained_name` for model to visualise"

    if parsed_args.mode == "stats" and parsed_args.pretrained_name is None:
        assert False, f"Must provide `pretrained_name` for stats calculation"

    return parsed_args


if __name__ == "__main__":
    parsed_args = parse_args(sys.argv[1:])
    if parsed_args.mode == "pretrain":
        exp_name = f"{parsed_args.name}.pretrain"
        if parsed_args.config is not None:
            config = get_config(parsed_args.config)
        else:
            config = get_default_config(pretrain=True)
        backbone = get_backbone(config)
        start_pretrain(config, backbone, exp_name)
    elif parsed_args.mode == "finetune":
        exp_name = f"{parsed_args.name}.finetune"
        if parsed_args.config is not None:
            config = get_config(parsed_args.config)
        else:
            config = get_default_config(pretrain=False)
        start_finetune(config, exp_name, parsed_args.pretrained_name, parsed_args.epoch)
    elif parsed_args.mode == "visualise":
        if parsed_args.config is not None:
            config = get_config(parsed_args.config)
        else:
            config = get_default_config(pretrain=False)
        save_visualisation(config, parsed_args.pretrained_name, parsed_args.name, parsed_args.epoch)
    elif parsed_args.mode == "stats":
        if parsed_args.config is not None:
            config = get_config(parsed_args.config)
        else:
            config = get_default_config(pretrain=False)
        save_visualisation(config, parsed_args.pretrained_name, parsed_args.name, parsed_args.epoch)
    elif parsed_args.mode == "scratchpad":
        print("Scratchpad for random code that needs access to modules within affectembed")
        from affectembed import get_config
        from affectembed.data.dataloading import load_data
        
        config = get_config('affectembed/configs/config_testing.yml')
        _, _ = load_data(config)
    else:
        assert False, f"Unkown training mode {parsed_args.mode}"
