# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Test scores of CSTA's untrained network, built as in its training script, as a reference
# for the training check.

import argparse
import json
import os
import sys
import tempfile

H5 = {"tvsum": "tvsum/data/eccv16_dataset_tvsum_google_pool5.h5", "summe": "sumMe/eccv16_dataset_summe_google_pool5.h5"}
DSNAME = {"tvsum": "TVSum", "summe": "SumMe"}
MODEL_ARGS = ["model_name", "Scale", "Softmax_axis", "Balance", "Positional_encoding", "Positional_encoding_shape",
              "Positional_encoding_way", "Dropout_on", "Dropout_ratio", "Classifier_on", "CLS_on", "CLS_mix",
              "key_value_emb", "Skip_connection", "Layernorm"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default=os.environ.get("GSB_DATA_ROOT"))
    ap.add_argument("--repo", default=".")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--datasets", default="tvsum,summe")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    csta_dir = os.path.join(repo, "third_party", "CSTA")
    sys.path.insert(0, csta_dir)
    os.chdir(csta_dir)
    import torch
    from config import get_config
    from dataset import create_dataloader
    from model import set_model
    from utils import report_params

    for ds in a.datasets.split(","):
        folds = json.load(open(os.path.join(repo, "configs", "splits", f"{ds}_splits.json"), encoding="utf-8"))
        tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        for k, s in enumerate(folds):
            tr = ",".join(x.split("/")[-1] for x in s["train_keys"])
            te = ",".join(x.split("/")[-1] for x in s["test_keys"])
            tmp.write(f"{DSNAME[ds]}/split{k}/{tr}/{te}\n")
        tmp.close()
        os.environ["GSB_CSTA_SPLITS"] = tmp.name
        os.environ["GSB_H5"] = os.path.join(a.data_root, H5[ds])
        os.environ["GSB_DATASETS"] = DSNAME[ds]
        loaders = create_dataloader(DSNAME[ds])
        for seed in (int(x) for x in a.seeds.split(",")):
            sys.argv = [sys.argv[0], "--seed", str(seed), "--device", a.device]
            config = get_config()
            kw = {k: getattr(config, k) for k in MODEL_ARGS}
            report_params(**kw)
            model = set_model(**kw)
            model.to(config.device)
            model.eval()
            out_dir = os.path.join(repo, a.runs, "csta", ds, f"seed{seed}", "untrained")
            os.makedirs(out_dir, exist_ok=True)
            for k, (_, test_loader) in enumerate(loaders):
                scores = {}
                with torch.no_grad():
                    for feature, _, _, video_num in test_loader:
                        output = model(feature.to(config.device))
                        scores[video_num] = output.squeeze().detach().cpu().numpy().tolist()
                json.dump(scores, open(os.path.join(out_dir, f"split{k}.json"), "w"))
            print(f"[md] csta untrained {ds} seed{seed}: {len(loaders)} splits -> {out_dir}")
        os.unlink(tmp.name)


if __name__ == "__main__":
    main()
