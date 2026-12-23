#!/usr/bin/env python3
"""
Generate `k8s/*.yaml` from `k8s/*.yaml.tmpl` using the values from `config.json`.

Every value (namespace, image, GPU, ...) comes from `config.json`. The generated .yaml
files are git-ignored since they contain environment-specific values.
    python3 scripts/generate_manifests.py                              # all templates -> k8s/<name>.yaml
    python3 scripts/generate_manifests.py --templates pvc translation  # only these templates
    python3 scripts/generate_manifests.py --get namespace              # print one config/derived value
"""

import argparse
import json
import sys

from pathlib import Path
from string import Template

ROOT: Path = Path(__file__).resolve().parent.parent

# 'dockerhub_namespace' and 'image_pull_secret' are not checked here, the job templates that use them need them set.
REQUIRED: list[str] = [
    "namespace",
    "gpu",
    "draft_model_name",
    "target_model_name",
    "dtype",
    "torch_cuda",
    "pvc_name",
    "pvc_size",
    "storage_class",
    "access_mode",
]


# Values of the job templates that config.json does not have to set. `--set key=value` overrides any value.
DEFAULTS: dict[str, str] = {
    "job_name": "overfitclub-speculative-decoding-dialogue",
    "gamma": "5",
    "temperature": "0",
    "num_examples": "100",
    "max_new_tokens": "128",  # The unconditional task.
    "ngram_tokens": "100000000",  # The corpus tokens the n-gram drafts are fitted on.
    "ngram_dataset": "monology/pile-uncopyrighted",  # The corpus the n-gram drafts are fitted on.
    "ngram_dataset_config": "",  # Its configuration, if it has one.
    "ngram_text_column": "text",  # Its text column, a dotted name for a nested one.
    "ngram_file": "/cache/ngram/counts.pt",  # Where the fitted counts go on the volume.
    "memory_limit": "96Gi",  # The weights go straight to the GPU, but the safetensors files are memory mapped.
    "gpu_product": "",  # The `nvidia.com/gpu.product` node label, to tell GPUs of one `gpu` label apart (40GB/80GB A100).
}


def load_config(path: Path = ROOT / "config.json", overrides: dict[str, str] | None = None) -> dict:
    """
    Load the configuration from config.json.

    Args:
        path: The path to the config.json file.
        overrides: Values that replace the ones of config.json and the defaults.

    Returns:
        A dictionary containing the configuration.

    Raises:
        SystemExit: If any required key is missing or empty.
    """

    cfg = {**DEFAULTS, **json.loads(path.read_text()), **(overrides or {})}
    missing: list[str] = [k for k in REQUIRED if not cfg.get(k)]
    if missing:
        sys.exit(f"config.json is missing/empty: {', '.join(missing)}")

    # An empty line in the node selector when no GPU product is asked for.
    cfg["gpu_product_selector"] = f"nvidia.com/gpu.product: {cfg['gpu_product']}" if cfg["gpu_product"] else ""

    return cfg


def main() -> None:
    argparser = argparse.ArgumentParser()

    argparser.add_argument("--templates", "-t", nargs="*", help="Template names (e.g. pvc, translation); default: all")
    argparser.add_argument("--get", "-g", help="Print a single config/derived value and exit")
    argparser.add_argument(
        "--set", "-s", nargs="*", default=[], metavar="KEY=VALUE", help="Override values of config.json for this run"
    )

    args: argparse.Namespace = argparser.parse_args()
    config: dict = load_config(overrides=dict(item.split("=", 1) for item in args.set))

    if args.get:
        print(config[args.get])
        return

    k8s: Path = ROOT / "k8s"
    paths: list[Path] = sorted(k8s.glob("*.yaml.tmpl"))
    if args.templates:
        paths = [k8s / f"{name}.yaml.tmpl" for name in args.templates]
    for p in paths:
        out: Path = p.with_suffix("")
        out.write_text(Template(p.read_text()).substitute(config).strip() + "\n")
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
