"""DNSMOS Pro (Cumlin et al., Interspeech 2024), all three trained variants.

The external checkout is located through ``DNSMOSPRO_REPO`` (default
``<backends>/dnsmospro_repo``) and must contain ``utils.py`` plus
``runs/{BVCC,NISQA,VCC2018}/model_best.pt``.
"""

from __future__ import annotations

import importlib.util

from .. import paths
from .. import runner_common as rc

COLUMNS = ["dnsmospro_bvcc", "dnsmospro_nisqa", "dnsmospro_vcc2018"]
VARIANTS = ("BVCC", "NISQA", "VCC2018")


def _load_utils(repo):
    utils_path = paths.require_file(repo / "utils.py", what="DNSMOS-Pro utils.py", env_var="DNSMOSPRO_REPO")
    spec = importlib.util.spec_from_file_location("dnsmospro_utils", utils_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> None:
    args = rc.base_parser(__doc__).parse_args(argv)
    import torch

    repo = paths.require_dir(paths.dnsmospro_repo(), what="DNSMOS-Pro repository", env_var="DNSMOSPRO_REPO")
    utils = _load_utils(repo)
    device = rc.torch_device()
    models = {}
    for variant in VARIANTS:
        weights = repo / "runs" / variant / "model_best.pt"
        paths.require_file(weights, what=f"DNSMOS-Pro {variant} weights", env_var="DNSMOSPRO_REPO")
        models[variant.lower()] = torch.jit.load(str(weights), map_location=device).eval()

    clips = rc.clip_list(args.corpus, sixteen_k=True)
    with (
        rc.ScoreWriter("dnsmospro", COLUMNS, corpus=args.corpus) as writer,
        rc.FailureLog("dnsmospro", corpus=args.corpus) as failures,
    ):
        for index, row in enumerate(clips.itertuples(index=False)):
            if row.clip_id in writer.done:
                continue
            try:
                wav, _ = rc.load_wav(row.path, expected_sr=16000)
                spec = torch.FloatTensor(utils.stft(wav)).to(device)
                values = []
                with torch.no_grad():
                    for model in models.values():
                        values.append(model(spec[None, None, ...])[0, 0].item())
                writer.write(row.clip_id, *values)
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 500 == 0:
                print(f"{index}/{len(clips)}", flush=True)
    print(f"done dnsmospro ({failures.count} failures)")


if __name__ == "__main__":
    main()
