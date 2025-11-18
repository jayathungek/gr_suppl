import sys
from pathlib import Path
from argparse import ArgumentParser

from affectembed import get_default_config
from affectembed.datasets.make_melspecs import  get_audio_transformer, make_melspectrograms
from affectembed.datasets.parse_filename import get_filename_parser
from affectembed.datasets.make_manifest import create_manifest, merge_manifests



def parse_args(args):
    parser = ArgumentParser(prog="affectembed.datasets")
    parser.add_argument("mode")
    parser.add_argument("-e", "--ext")

    parsed_args = parser.parse_args(args)
    return parsed_args


if __name__ == "__main__":
    parsed_args = parse_args(sys.argv[1:])
    config = get_default_config()
    if parsed_args.mode == "process_audio":
        audio_tfm = get_audio_transformer(config)
        make_melspectrograms(config, audio_tfm)
    elif parsed_args.mode == "generate_manifest":
        dataset_to_use = config["training"]["dataset"]
        dataset_path = Path(config["datasets"][dataset_to_use]["root"])
        manifest_name = config["datasets"][dataset_to_use]["manifest"]
        parser = get_filename_parser(dataset_to_use)
        manifest_path = create_manifest(dataset_path, parsed_args.ext, parser, manifest_name)
    else:
        assert False, f"Mode {parse_args.mode} not implemented"
        
    