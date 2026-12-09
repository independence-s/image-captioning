"""Full Flickr30k baseline: fresh decoder, frozen pretrained encoder, patience 4."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_experiment_b import main


if __name__ == '__main__':
    main(['--output', 'outputs/experiment_c', '--limit', '29000',
          '--epochs', '20', '--patience', '4', *sys.argv[1:]])
