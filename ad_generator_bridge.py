"""
Subprocess bridge: runs the ad-generator pipeline in the ad-generator/src CWD
so the YOLO model relative path resolves correctly.

Called by main.py via asyncio subprocess:
    python ad_generator_bridge.py \
        --image  <path> \
        --template <path> \
        --output <path> \
        --headline <str> \
        --subheadline <str> \
        --highlight <str> \
        --cta <str>
"""

import argparse
import os
import sys

# --- resolve ad-generator/src BEFORE any local imports ---
_BRIDGE_DIR = os.path.dirname(os.path.abspath(__file__))
AD_GEN_SRC = os.path.abspath(
    os.path.join(_BRIDGE_DIR, '..', 'ad-generator', 'src')
)

# Change CWD so YOLO("yolov8n.pt") resolves to the correct .pt file
os.chdir(AD_GEN_SRC)
sys.path.insert(0, AD_GEN_SRC)

from main import run_pipeline


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image',      required=True)
    parser.add_argument('--template',   required=True)
    parser.add_argument('--output',     required=True)
    parser.add_argument('--headline',    required=True)
    parser.add_argument('--subheadline', required=True)
    parser.add_argument('--highlight',   required=True)
    parser.add_argument('--cta',         default='APPLY NOW')
    args = parser.parse_args()

    text_data = {
        'headline':    args.headline,
        'subheadline': args.subheadline,
        'highlight':   args.highlight,
        'cta':         args.cta,
    }

    run_pipeline(args.image, args.template, text_data, args.output)
