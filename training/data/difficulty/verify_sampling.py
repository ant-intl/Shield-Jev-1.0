import argparse
import json

from training.data.mixture.verify import verify


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--rows', type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(verify(args.config, args.rows), ensure_ascii=False))
