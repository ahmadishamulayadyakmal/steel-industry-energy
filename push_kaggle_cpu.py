#!/usr/bin/env python3
"""Push a notebook to Kaggle CPU via REST POST /api/v1/kernels/push.

Local copy of custom.kaggle's push_kernel.py with datasetDataSources removed
(this project downloads data.csv from UCI inside the notebook; no Kaggle
dataset is needed) and GPU disabled (small tabular data; CPU is enough).
Usage: push_kaggle_cpu.py <notebook.ipynb> <slug> <title>
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused, verify the endpoint")


def main():
    nb_path, slug, title = sys.argv[1], sys.argv[2], sys.argv[3]
    text = Path(nb_path).read_text()
    body = {
        "slug": f"ahmadishamul/{slug}",
        "newTitle": title,
        "text": text,
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": False,
        "enableInternet": True,
        "kernelExecutionType": "SaveAndRunAll",
        "sessionTimeoutSeconds": 7200,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        "https://www.kaggle.com/api/v1/kernels/push",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    add_surrogate_to_request(req, "custom.kaggle", allowed_hosts=["www.kaggle.com"])
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=120) as resp:
            print(resp.read().decode())
            return 0
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()[:3000]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
