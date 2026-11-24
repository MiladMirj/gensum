# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Writes the two derived forms of the 20% validation carve-out read by the repositories,
# and checks them against the original split files.

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

for ds in ("tvsum", "summe"):
    canon = json.load(open(os.path.join(HERE, f"{ds}_splits.json"), encoding="utf-8"))
    v20 = json.load(open(os.path.join(HERE, f"{ds}_splits_val20.json"), encoding="utf-8"))
    assert len(canon) == len(v20) == 5
    tt, sd = [], []
    for k, (c, v) in enumerate(zip(canon, v20)):
        assert sorted(v["test_keys"]) == sorted(c["test_keys"]), (ds, k)
        assert sorted(v["train_keys"] + v["val_keys"]) == sorted(c["train_keys"]), (ds, k)
        assert not set(v["val_keys"]) & set(v["train_keys"]), (ds, k)
        tt.append({"train_keys": list(v["train_keys"]), "test_keys": list(v["val_keys"]) + list(v["test_keys"])})
        sd.append({"train": list(v["train_keys"]), "val": list(v["val_keys"]), "test": list(v["test_keys"])})
    smoke = json.load(open(os.path.join(HERE, "smoke", f"{ds}_splits.json"), encoding="utf-8"))
    assert sorted(smoke[0]["test_keys"]) == sorted(canon[0]["test_keys"])
    for name, obj in ((f"{ds}_val20_traintest_splits.json", tt), (f"{ds}_val20_summdiff_splits.json", sd)):
        smoke_too = name.endswith("traintest_splits.json")
        for path, o in [(os.path.join(HERE, name), obj)] + ([(os.path.join(HERE, "smoke", name), obj[:1])] if smoke_too else []):
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(o, f, indent=1)
        print(f"{name}: " + ", ".join(f"fold {k} train {len(x.get('train_keys', x.get('train')))}" for k, x in enumerate(obj)))
