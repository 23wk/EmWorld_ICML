import json
import argparse
from trainer import train


def main():
    args = setup_parser().parse_args()
    param = load_json(args.config)
    args = vars(args)  # Converting argparse Namespace to a dict.
    args.update(param)  # Add parameters from json
    train(args)


def load_json(settings_path):
    with open(settings_path) as data_file:
        param = json.load(data_file)

    return param


def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple continual learning algorthms.')
    parser.add_argument('--config', type=str, default='./exps/finetune.json',help='Json file of settings.')
    parser.add_argument("--order", type=int, default=1, help="Order of the task")
    parser.add_argument('--orth_scale', type=float, default=0.30)
    parser.add_argument('--tau_scales', type=float, default=0.20)

    return parser


if __name__ == '__main__':
    main()
