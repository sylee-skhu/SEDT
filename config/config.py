import argparse

import yaml


def load_config(path):
    with open(path) as f:
        sections = yaml.safe_load(f)
    return argparse.Namespace(**{key: value for section in sections.values() for key, value in section.items()})


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    return load_config(parser.parse_args().config)
