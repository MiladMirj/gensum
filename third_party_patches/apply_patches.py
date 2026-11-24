# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Applies the patches to the third-party repositories at their pinned commits (seeding,
# score export, per-epoch capture, compatibility fixes); idempotent.

import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TP = os.path.join(ROOT, "third_party")
FILES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "files")
MARK = "# gensum-bench patch"
DEVICE_LINE = "GSB_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  " + MARK


def patch_set_fingerprint():
    import hashlib
    h = hashlib.sha256()
    for p in [os.path.abspath(__file__)] + sorted(os.path.join(FILES, f) for f in os.listdir(FILES)):
        h.update(open(p, "rb").read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def patch(repo, rel, old, new, count=0):
    path = os.path.join(TP, repo, rel)
    text = open(path, encoding="utf-8").read()
    if new in text and (old not in text or old in new):
        print(f"  = {repo}/{rel}: already patched")
        return
    if old not in text:
        sys.exit(f"ERROR {repo}/{rel}: anchor not found (upstream changed?):\n{old[:200]}")
    text = text.replace(old, new, count) if count else text.replace(old, new)
    open(path, "w", encoding="utf-8", newline="").write(text)
    print(f"  + {repo}/{rel}")


def add_file(repo, rel, src):
    dst = os.path.join(TP, repo, rel)
    shutil.copyfile(os.path.join(FILES, src), dst)
    print(f"  + {repo}/{rel} (added)")


def cuda_to_device(repo, rel, after_import="import torch\n"):
    patch(repo, rel, after_import, after_import + DEVICE_LINE + "\n", count=1)
    patch(repo, rel, ".cuda()", ".to(GSB_DEVICE)")


SEED_BLOCK = (
    "import os, random  " + MARK + "\n"
    "import numpy as _np\n"
    "import torch as _torch\n"
    "_seed = int(os.environ.get('GSB_SEED', 0))\n"
    "random.seed(_seed); _np.random.seed(_seed); _torch.manual_seed(_seed); _torch.cuda.manual_seed_all(_seed)\n"
)


def dr_dsn():
    r = "pytorch-vsumm-reinforce"
    patch(r, "vsum_tools.py", "xrange(", "range(")
    patch(r, "knapsack.py", "xrange(", "range(")
    patch(r, "knapsack.py", "    print picks", "    print(picks)")
    patch(r, "models.py", "p = F.sigmoid(self.fc(h))", "p = torch.sigmoid(self.fc(h))")
    patch(r, "rewards.py", "dist_mat.addmm_(1, -2, _seq, _seq.t())",
          "dist_mat.addmm_(_seq, _seq.t(), beta=1, alpha=-2)  " + MARK)
    patch(r, "main.py", "torch.manual_seed(args.seed)\n",
          "torch.manual_seed(args.seed)\nnp.random.seed(args.seed)  " + MARK + "\n", count=1)
    patch(r, "main.py",
          "    write_json(reward_writers, osp.join(args.save_dir, 'rewards.json'))\n"
          "    evaluate(model, dataset, test_keys, use_gpu)\n",
          "    write_json(reward_writers, osp.join(args.save_dir, 'rewards.json'))\n"
          "    evaluate(model, dataset, test_keys, use_gpu)\n"
          "    if args.save_results:  " + MARK + ": scores of the training videos (no labels used)\n"
          "        with torch.no_grad(), h5py.File(osp.join(args.save_dir, 'result_train.h5'), 'w') as h5t:\n"
          "            model.eval()\n"
          "            for key in train_keys:\n"
          "                seq = torch.from_numpy(dataset[key]['features'][...]).unsqueeze(0)\n"
          "                if use_gpu: seq = seq.cuda()\n"
          "                h5t.create_dataset(key + '/score', data=model(seq).data.cpu().squeeze().numpy())\n")


def apostolidis(repo, old_save_dir):
    patch(repo, "model/data_loader.py", "import json\n", "import json\nimport os  " + MARK + "\n", count=1)
    patch(repo, "model/data_loader.py", "self.name = 'tvsum'",
          "self.name = os.environ['GSB_DATASET']  " + MARK)
    patch(repo, "model/data_loader.py",
          "['../data/SumMe/eccv16_dataset_summe_google_pool5.h5',\n"
          "                         '../data/TVSum/eccv16_dataset_tvsum_google_pool5.h5']",
          "[os.environ['GSB_H5'], os.environ['GSB_H5']]  " + MARK)
    patch(repo, "model/data_loader.py", "['../data/splits/' + self.name + '_splits.json']",
          "[os.environ['GSB_SPLITS']]  " + MARK)
    patch(repo, "model/configs.py", "import argparse\n", "import argparse\nimport os  " + MARK + "\n", count=1)
    patch(repo, "model/configs.py", f"save_dir = Path('{old_save_dir}')",
          f"save_dir = Path(os.environ.get('GSB_EXP_DIR', '{old_save_dir}'))  " + MARK)
    patch(repo, "model/main.py", "from configs import get_config\n", SEED_BLOCK + "from configs import get_config\n", count=1)


def sum_gan_aae():
    r = "SUM-GAN-AAE"
    apostolidis(r, "exp0")
    patch(r, "model/configs.py",
          "        self.save_dir = save_dir.joinpath(video_type, 'models/split'+str(self.split_index))\n",
          "        self.save_dir = save_dir.joinpath(video_type, 'models/split'+str(self.split_index))\n"
          "        for _d in (self.log_dir, self.score_dir, self.save_dir):  " + MARK + "\n"
          "            _d.mkdir(parents=True, exist_ok=True)\n")
    cuda_to_device(r, "model/solver.py")
    cuda_to_device(r, "model/layers/summarizer.py")
    patch(r, "model/solver.py", DEVICE_LINE + "\n",
          DEVICE_LINE + "\nimport os as _os  " + MARK + "\n"
          "GSB_NO_ADV = _os.environ.get('GSB_NO_ADV', '0') == '1'  " + MARK + "\n", count=1)
    patch(r, "model/solver.py", "                d_loss = reconstruction_loss + g_loss\n",
          "                d_loss = reconstruction_loss + (0.0 * g_loss if GSB_NO_ADV else g_loss)  " + MARK + "\n")
    patch(r, "model/solver.py",
          "                torch.nn.utils.clip_grad_norm(self.model.parameters(), self.config.clip)\n"
          "                self.c_optimizer.step()\n",
          "                torch.nn.utils.clip_grad_norm(self.model.parameters(), self.config.clip)\n"
          "                if not GSB_NO_ADV:  " + MARK + ": the discriminator is not trained in the ablation\n"
          "                    self.c_optimizer.step()\n")


def ac_sum_gan():
    r = "AC-SUM-GAN"
    apostolidis(r, "../exp1")
    patch(r, "model/configs.py",
          "        self.save_dir = save_dir.joinpath(video_type, 'models/split' + str(self.split_index))\n",
          "        self.save_dir = save_dir.joinpath(video_type, 'models/split' + str(self.split_index))\n"
          "        for _d in (self.log_dir, self.score_dir, self.save_dir):  " + MARK + "\n"
          "            _d.mkdir(parents=True, exist_ok=True)\n")
    cuda_to_device(r, "model/solver.py")
    cuda_to_device(r, "model/layers/summarizer.py")


def h_smae():
    r = "H-SMAE"
    add_file(r, "gsb_ortools_compat.py", "gsb_ortools_compat.py")
    patch(r, "utils/knapsack.py", "from ortools.algorithms import pywrapknapsack_solver\n",
          "try:  " + MARK + ": ortools >= 9.8 removed the legacy API\n"
          "    from ortools.algorithms import pywrapknapsack_solver\n"
          "except ImportError:\n"
          "    import gsb_ortools_compat; gsb_ortools_compat.install()\n"
          "    from ortools.algorithms import pywrapknapsack_solver\n", count=1)
    patch(r, "utils/knapsack.py", ".astype(np.int)", ".astype(int)")
    patch(r, "model/AONet.py", "rnd_seed = 12345", "rnd_seed = int(os.environ.get('GSB_SEED', 12345))  " + MARK)
    patch(r, "config.py", "self.epochs_max = 300",
          "self.epochs_max = int(os.environ.get('GSB_EPOCHS', 300))  " + MARK)
    patch(r, "config.py", "self.use_cuda = True",
          "self.use_cuda = __import__('torch').cuda.is_available()  " + MARK)
    patch(r, "utils/tools.py", "shot_feat = torch.zeros([1,len(shot_range) - 1, 1024]).cuda()",
          "shot_feat = torch.zeros([1,len(shot_range) - 1, 1024]).to(frame_feat.device)  " + MARK)
    patch(r, "model/VSNet.py", "avg_gloss = torch.as_tensor(avg_gloss).cuda()",
          "avg_gloss = torch.as_tensor([float(x) for x in avg_gloss])  " + MARK)
    patch(r, "model/VSNet.py",
          "        summary = self.forward_(keys,is_train=False)\n",
          "        summary = self.forward_(keys,is_train=False)\n"
          "        self._gsb_last = {k: list(v) for k, v in summary.items()}  " + MARK + "\n")
    patch(r, "model/VSNet.py",
          "                max_fscore_diversity = diversity_score\n",
          "                max_fscore_diversity = diversity_score\n"
          "                self._gsb_best = {k: list(v) for k, v in self._gsb_last.items()}  " + MARK + "\n")
    patch(r, "model/VSNet.py",
          "        return max_val_fscore, max_val_fscore_epoch, max_fscore_diversity\n",
          "        self._gsb_dump()  " + MARK + "\n"
          "        return max_val_fscore, max_val_fscore_epoch, max_fscore_diversity\n\n"
          "    def _gsb_dump(self):  " + MARK + ": shot scores -> one score per sampled frame (picks)\n"
          "        import json\n"
          "        out = os.environ.get('GSB_OUT')\n"
          "        if not out:\n"
          "            return\n"
          "        os.makedirs(out, exist_ok=True)\n"
          "        for tag, summ in (('', self._gsb_last), ('_besttest', getattr(self, '_gsb_best', self._gsb_last))):\n"
          "            res = {}\n"
          "            for key, shot_scores in summ.items():\n"
          "                d = self.get_data(key)\n"
          "                cps, picks = d['change_points'][...], d['picks'][...]\n"
          "                shot_scores = norm_shot_score(list(shot_scores))  # as upstream eval_summary\n"
          "                s = []\n"
          "                for p in picks:\n"
          "                    k = next((i for i, (a, b) in enumerate(cps) if a <= p <= b), len(cps) - 1)\n"
          "                    s.append(float(shot_scores[k]))\n"
          "                res[key.split('/')[-1]] = s\n"
          "            with open(os.path.join(out, 'split{}{}.json'.format(self.split_id, tag)), 'w') as f:\n"
          "                json.dump(res, f)\n")
    patch(r, "model/VSNet.py", "import torch\n", "import torch\nimport os  " + MARK + "\n", count=1)


def summdiff():
    r = "SummDiff"
    patch(r, "main.py", "import numpy as np\n", "import numpy as np\n" + SEED_BLOCK, count=1)
    patch(r, "main.py", "num_workers=4,", "num_workers=int(os.environ.get('GSB_NUM_WORKERS', 4)),")
    cuda_to_device(r, "networks/summ_diff/transformer.py")
    patch(r, "model/solver.py", "            torch.manual_seed(204)\n",
          "            torch.manual_seed(int(os.environ.get('GSB_SEED', 204)))  " + MARK + "\n", count=1)
    patch(r, "model/solver.py", "        self.model.eval()\n\n        fscore_history = []\n",
          "        self.model.eval()\n        self._gsb_scores = {}  " + MARK + "\n\n        fscore_history = []\n")
    patch(r, "model/solver.py", "            score = score.squeeze().cpu()\n",
          "            score = score.squeeze().cpu()\n"
          "            if test and 'video_name' in data:  " + MARK + "\n"
          "                self._gsb_scores[data['video_name'][0]] = score.float().numpy().reshape(-1).tolist()\n")
    patch(r, "model/solver.py",
          "            test_fscore, test_map50, test_map15, test_kTau, test_sRho = self.evaluate(dataloader=self.test_loader, test=True)\n",
          "            test_fscore, test_map50, test_map15, test_kTau, test_sRho = self.evaluate(dataloader=self.test_loader, test=True)\n"
          "            if os.environ.get('GSB_OUT'):  " + MARK + ": one file per selected checkpoint\n"
          "                import json\n"
          "                os.makedirs(os.environ['GSB_OUT'], exist_ok=True)\n"
          "                _tag = os.path.basename(os.path.dirname(ckpt_path)) if ckpt_path else 'last'\n"
          "                with open(os.path.join(os.environ['GSB_OUT'], f'split{self.config.split}_{_tag}.json'), 'w') as _f:\n"
          "                    json.dump(self._gsb_scores, _f)\n")

    patch(r, "model/mrsum_dataset.py", "import json\n", "import json\nimport os  " + MARK + "\n", count=1)
    patch(r, "model/mrsum_dataset.py",
          "            with open(file, 'r') as f:\n                self.split = json.loads(f.read())[split][mode]\n",
          "            file = os.environ.get('GSB_SPLIT_FILE', file)  " + MARK + "\n"
          "            with open(file, 'r') as f:\n                self.split = json.loads(f.read())[split][mode]\n")
    patch(r, "model/solver.py", "        best_ktau_epoch = 0\n\n        if self.config.ema == True:\n",
          "        best_ktau_epoch = 0\n"
          "        self._gsb_log = {'loss': [], 'val_ktau': [], 'val_f1': []}  " + MARK + ": training diagnostics\n"
          "        if os.environ.get('GSB_SAVE_LAST'):  " + MARK + ": the untrained network, reference of the diagnostics\n"
          "            _d = os.path.join(self.config.save_dir_root, 'init_model')\n"
          "            os.makedirs(_d, exist_ok=True)\n"
          "            self.gsb_init_ckpt = os.path.join(_d, 'init.pkl')\n"
          "            torch.save(self.model.state_dict(), self.gsb_init_ckpt)\n"
          "\n        if self.config.ema == True:\n")
    patch(r, "model/solver.py",
          '            print("   [Epoch {0}] Train loss: {1:.05f}".format(epoch_i, loss))\n',
          '            print("   [Epoch {0}] Train loss: {1:.05f}".format(epoch_i, loss))\n'
          "            self._gsb_log['loss'].append(float(loss))  " + MARK + "\n"
          "            self._gsb_log['val_ktau'].append(float(val_kTau))\n"
          "            self._gsb_log['val_f1'].append(float(val_f1score))\n"
          "            _every = int(os.environ.get('GSB_SAVE_EVERY', 0))  " + MARK + ": snapshots (diagnostic only)\n"
          "            if _every and (epoch_i + 1) % _every == 0:\n"
          "                _d = os.path.join(self.config.save_dir_root, 'epochs', f'ep{epoch_i + 1:03d}')\n"
          "                os.makedirs(_d, exist_ok=True)\n"
          "                torch.save(self.model.state_dict(), os.path.join(_d, 'model.pkl'))\n")
    patch(r, "model/solver.py", "        if self.config.train_val == False:\n            return f1_save_ckpt_path",
          "        if os.environ.get('GSB_SAVE_LAST'):  " + MARK + ": the last epoch (the survey's checkpoint rule)\n"
          "            _d = os.path.join(self.config.save_dir_root, 'last_model')\n"
          "            os.makedirs(_d, exist_ok=True)\n"
          "            self.gsb_last_ckpt = os.path.join(_d, 'last.pkl')\n"
          "            torch.save(self.model.state_dict(), self.gsb_last_ckpt)\n"
          "            if os.environ.get('GSB_OUT'):\n"
          "                os.makedirs(os.environ['GSB_OUT'], exist_ok=True)\n"
          "                with open(os.path.join(os.environ['GSB_OUT'], f'split{self.config.split}_trainlog.json'), 'w') as _f:\n"
          "                    __import__('json').dump(self._gsb_log, _f)\n"
          "\n        if self.config.train_val == False:\n            return f1_save_ckpt_path")
    patch(r, "main.py",
          "                    for path in ckpt_paths_list:\n"
          "                        test_f1, test_map50, test_map15, test_kTau, test_sRho = solver.test(path)\n",
          "                    for path in ckpt_paths_list:\n"
          "                        test_f1, test_map50, test_map15, test_kTau, test_sRho = solver.test(path)\n"
          "                    if os.environ.get('GSB_SAVE_LAST'):  " + MARK + ": the last epoch, then the untrained network\n"
          "                        test_f1, test_map50, test_map15, test_kTau, test_sRho = solver.test(solver.gsb_last_ckpt)\n"
          "                        solver.test(solver.gsb_init_ckpt)\n", count=1)
    patch(r, "main.py", "                test_model_ckpt_path = config.best_ktau_save_dir + '/best_ktau.pkl'\n",
          "                test_model_ckpt_path = config.best_ktau_save_dir + '/best_ktau.pkl'\n"
          "                if os.environ.get('GSB_TEST_CKPT'):  " + MARK + ": e.g. last_model/last.pkl\n"
          "                    test_model_ckpt_path = os.path.join(config.save_dir_root, os.environ['GSB_TEST_CKPT'])\n")


def llmvs():
    r = "LLMVS"
    patch(r, "train.py", "seed_everything(1112)", "seed_everything(int(os.environ.get('GSB_SEED', 1112)))  " + MARK)
    patch(r, "networks/model.py", "seed_everything(1112)",
          "seed_everything(int(__import__('os').environ.get('GSB_SEED', 1112)))  " + MARK)
    patch(r, "train.py", "                    gpus=-1,\n",
          "                    gpus=int(os.environ.get('GSB_GPUS', -1)),  " + MARK + "\n")
    add_file(r, "gsb_dump_scores.py", "llmvs_gsb_dump_scores.py")


def _dump_json_code(indent, var, name):
    p = " " * indent
    return (f"{p}if os.environ.get('GSB_OUT'):  {MARK}\n"
            f"{p}    import json as _gsb_json\n"
            f"{p}    os.makedirs(os.environ['GSB_OUT'], exist_ok=True)\n"
            f"{p}    with open(os.path.join(os.environ['GSB_OUT'], {name}), 'w') as _gsb_f:\n"
            f"{p}        _gsb_json.dump({var}, _gsb_f)\n")


def pgl_sum():
    r = "PGL-SUM"
    patch(r, "model/data_loader.py", "import json\n", "import json\nimport os  " + MARK + "\n", count=1)
    patch(r, "model/data_loader.py",
          "['../PGL-SUM/data/datasets/SumMe/eccv16_dataset_summe_google_pool5.h5',\n"
          "                         '../PGL-SUM/data/datasets/TVSum/eccv16_dataset_tvsum_google_pool5.h5']",
          "[os.environ['GSB_H5'], os.environ['GSB_H5']]  " + MARK)
    patch(r, "model/data_loader.py", "['../PGL-SUM/data/datasets/splits/' + self.name + '_splits.json']",
          "[os.environ['GSB_SPLITS']]  " + MARK)
    patch(r, "model/configs.py", "import argparse\n", "import argparse\nimport os  " + MARK + "\n", count=1)
    patch(r, "model/configs.py", "save_dir = Path('../PGL-SUM/Summaries/PGL-SUM/exp1')",
          "save_dir = Path(os.environ.get('GSB_EXP_DIR', '../PGL-SUM/Summaries/PGL-SUM/exp1'))  " + MARK)


def csta():
    r = "CSTA"
    patch(r, "config.py", "import argparse\n", "import argparse\nimport os  " + MARK + "\n", count=1)
    patch(r, "config.py", "self.datasets = ['SumMe','TVSum']",
          "self.datasets = os.environ['GSB_DATASETS'].split(',') if os.environ.get('GSB_DATASETS') "
          "else ['SumMe','TVSum']  " + MARK)
    patch(r, "dataset.py", "import h5py\n", "import h5py\nimport os  " + MARK + "\n", count=1)
    patch(r, "dataset.py", "open(f'./splits/{dataset}_splits.txt','r')",
          "open(os.environ.get('GSB_CSTA_SPLITS', f'./splits/{dataset}_splits.txt'),'r')")
    patch(r, "dataset.py", "data_path = f'./data/eccv16_dataset_{dataset.lower()}_google_pool5.h5'",
          "data_path = os.environ.get('GSB_H5', f'./data/eccv16_dataset_{dataset.lower()}_google_pool5.h5')  " + MARK)
    patch(r, "train.py", "import h5py\n", "import h5py\nimport os  " + MARK + "\n", count=1)
    patch(r, "train.py", "h5py.File(f'./data/eccv16_dataset_{dataset_name.lower()}_google_pool5.h5','r')",
          "h5py.File(os.environ.get('GSB_H5', f'./data/eccv16_dataset_{dataset_name.lower()}_google_pool5.h5'),'r')")
    patch(r, "train.py", "        model_selection_spear = -1\n",
          "        model_selection_spear = -1\n        _gsb_best = {}  " + MARK + "\n", count=1)
    patch(r, "train.py", "            val_spears = []\n            val_kendalls = []\n",
          "            val_spears = []\n            val_kendalls = []\n"
          "            _gsb_epoch = {}  " + MARK + ": this epoch's test scores\n")
    patch(r, "train.py", "                        scores = output.squeeze().clone().detach().cpu().numpy().tolist()\n",
          "                        scores = output.squeeze().clone().detach().cpu().numpy().tolist()\n"
          "                        _gsb_epoch[video_num] = scores  " + MARK + "\n")
    patch(r, "train.py",
          "                model_selection_spear = np.mean(val_spears)\n"
          "                torch.save(model.state_dict(), './tmp/weight.pt')\n",
          "                model_selection_spear = np.mean(val_spears)\n"
          "                _gsb_best = dict(_gsb_epoch)  " + MARK + ": upstream's test-selected epoch\n"
          "                torch.save(model.state_dict(), os.environ.get('GSB_CKPT', './tmp/weight.pt'))\n")
    patch(r, "train.py", "        shutil.move('./tmp/weight.pt', f'./weights/{dataset}/split{split_id+1}.pt')\n",
          "        if not os.environ.get('GSB_CKPT'):  " + MARK + "\n"
          "            shutil.move('./tmp/weight.pt', f'./weights/{dataset}/split{split_id+1}.pt')\n"
          + _dump_json_code(8, "_gsb_epoch", "f'split{split_id}.json'")
          + _dump_json_code(8, "_gsb_best", "f'split{split_id}_besttest.json'"))


def vasnet():
    r = "VASNet"
    add_file(r, "gsb_ortools_compat.py", "gsb_ortools_compat.py")
    patch(r, "knapsack.py", "from ortools.algorithms import pywrapknapsack_solver\n",
          "try:  " + MARK + ": ortools >= 9.8 removed the legacy API\n"
          "    from ortools.algorithms import pywrapknapsack_solver\n"
          "except ImportError:\n"
          "    import gsb_ortools_compat; gsb_ortools_compat.install()\n"
          "    from ortools.algorithms import pywrapknapsack_solver\n", count=1)
    patch(r, "knapsack.py", ".astype(np.int)", ".astype(int)")
    patch(r, "sys_utils.py", "import pkg_resources\n",
          "try:\n    import pkg_resources\nexcept ImportError:  " + MARK + "\n    pkg_resources = None\n", count=1)
    patch(r, "sys_utils.py", "pkg_resources.get_distribution(\"torchvision\").version",
          "__import__('importlib.metadata', fromlist=['version']).version('torchvision')  " + MARK)
    patch(r, "config.py", "self.use_cuda = True",
          "self.use_cuda = __import__('torch').cuda.is_available()  " + MARK)
    patch(r, "config.py", "self.epochs_max = 300",
          "self.epochs_max = int(__import__('os').environ.get('GSB_EPOCHS', 300))  " + MARK)
    patch(r, "main.py", "        rnd_seed = 12345\n",
          "        rnd_seed = int(os.environ.get('GSB_SEED', 12345))  " + MARK + "\n")
    patch(r, "main.py", "        f_score, video_scores = self.eval_summary(summary, keys, metric=self.dataset_name,\n",
          "        self._gsb_last = {k.split('/')[-1]: [float(x) for x in v] for k, v in summary.items()}  " + MARK + "\n"
          "        f_score, video_scores = self.eval_summary(summary, keys, metric=self.dataset_name,\n", count=1)
    patch(r, "main.py", "                max_val_fscore_epoch = epoch\n",
          "                max_val_fscore_epoch = epoch\n"
          "                self._gsb_best = dict(self._gsb_last)  " + MARK + ": upstream's test-selected epoch\n")
    patch(r, "main.py", "            torch.save(self.model.state_dict(), os.path.join(path, filename))\n",
          "            if not os.environ.get('GSB_OUT'):  " + MARK + ": scores are dumped instead\n"
          "                torch.save(self.model.state_dict(), os.path.join(path, filename))\n")
    patch(r, "main.py", "        return max_val_fscore, max_val_fscore_epoch\n",
          _dump_json_code(8, "self._gsb_last", "'split{}.json'.format(self.split_id)")
          + _dump_json_code(8, "self._gsb_best", "'split{}_besttest.json'.format(self.split_id)")
          + "        return max_val_fscore, max_val_fscore_epoch\n", count=1)


GRAVIT_SPLIT_ANCHOR = (
    "                video_idx = train_ids.pop(train_idx)\n"
    "                dataset[video_idx][\"purpose\"] = \"val\"\n")


def gravit():
    r = "GraVi-T"
    patch(r, "data/generate_temporal_graphs.py", GRAVIT_SPLIT_ANCHOR,
          GRAVIT_SPLIT_ANCHOR +
          "            if os.environ.get('GSB_SPLITS'):  " + MARK + ": the canonical fold's test videos\n"
          "                import json as _gsb_json\n"
          "                for _i in all_ids:\n"
          "                    dataset[_i]['purpose'] = 'train'\n"
          "                with open(os.environ['GSB_SPLITS']) as _f:\n"
          "                    _folds = _gsb_json.load(_f)\n"
          "                if split_i > len(_folds):  # a split file with fewer folds (smoke test)\n"
          "                    continue\n"
          "                for _k in _folds[split_i - 1]['test_keys']:\n"
          "                    dataset[int(_k.split('_')[-1]) - 1]['purpose'] = 'val'\n", count=1)
    patch(r, "gravit/__init__.py", "from pkg_resources import get_distribution\n",
          "try:  " + MARK + "\n    from pkg_resources import get_distribution\nexcept ImportError:\n"
          "    get_distribution = None\n", count=1)
    patch(r, "data/generate_temporal_graphs.py", "Pool(processes=20)",
          "Pool(processes=int(os.environ.get('GSB_NUM_WORKERS', 20)))")
    patch(r, "gravit/datasets/dataset_context_reasoning.py", "data = torch.load(self.all_graphs[idx])",
          "data = torch.load(self.all_graphs[idx], weights_only=False)  " + MARK)
    patch(r, "tools/train_context_reasoning.py", "import yaml\n", "import yaml\n" + SEED_BLOCK, count=1)
    patch(r, "tools/train_context_reasoning.py", "    logger.info('Training finished')\n",
          "    logger.info('Training finished')\n"
          "    # " + MARK.lstrip('# ') + ": test scores (sigmoid of the logits, as upstream's VS formatter) of the LAST\n"
          "    # epoch and of upstream's checkpoint (lowest loss on the test fold), one score per sampled frame\n"
          "    for _tag, _sd in (('', None), ('_besttest', os.path.join(path_result, 'ckpt_best.pt'))):\n"
          "        if _sd is not None:\n"
          "            model.load_state_dict(torch.load(_sd, map_location=device))\n"
          "        model.eval()\n"
          "        _gsb = {}\n"
          "        with torch.no_grad():\n"
          "            for data in val_loader:\n"
          "                c = data.c.to(device) if cfg['use_spf'] else None\n"
          "                logits = model(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device), c)\n"
          "                _gsb[f'video_{data.g.tolist()[0]}'] = torch.sigmoid(logits.squeeze().cpu()).reshape(-1).tolist()\n"
          + _dump_json_code(8, "_gsb", "f'split{int(cfg[\"split\"]) - 1}{_tag}.json'"))


def _capture_code(indent, var, split_expr, epoch_expr):
    p = " " * indent
    return (f"{p}if os.environ.get('GSB_CAPTURE'):  {MARK}: this epoch's predictions (configs/RULES.md)\n"
            f"{p}    import json as _gsb_json\n"
            f"{p}    _gsb_d = os.path.join(os.environ['GSB_CAPTURE'], 'split{{}}'.format({split_expr}))\n"
            f"{p}    os.makedirs(_gsb_d, exist_ok=True)\n"
            f"{p}    with open(os.path.join(_gsb_d, 'ep{{:03d}}.json'.format({epoch_expr})), 'w') as _gsb_f:\n"
            f"{p}        _gsb_json.dump({{str(_k).split('/')[-1]: _v for _k, _v in {var}.items()}}, _gsb_f)\n")


def cap_dr_dsn():
    r = "pytorch-vsumm-reinforce"
    anchor = '        print("epoch {}/{}\\t reward {}\\t".format(epoch+1, args.max_epoch, epoch_reward))\n'
    patch(r, "main.py", anchor, anchor +
          "        _gsb_cap = {}  " + MARK + ": the test scores of this epoch, as evaluate() computes them\n"
          "        if os.environ.get('GSB_CAPTURE'):\n"
          "            with torch.no_grad():\n"
          "                model.eval()\n"
          "                for _k in test_keys:\n"
          "                    _s = torch.from_numpy(dataset[_k]['features'][...]).unsqueeze(0)\n"
          "                    if use_gpu: _s = _s.cuda()\n"
          "                    _gsb_cap[_k] = model(_s).data.cpu().squeeze().numpy().astype(float).tolist()\n"
          "            model.train()\n"
          + _capture_code(8, "_gsb_cap", "args.split_id", "epoch"), count=1)


def cap_h_smae():
    r = "H-SMAE"
    patch(r, "model/VSNet.py", "    def _gsb_dump(self):  " + MARK,
          "    def _gsb_perpick(self, summ):  " + MARK + ": shot scores -> one score per sampled frame, as _gsb_dump\n"
          "        cache = self.__dict__.setdefault('_gsb_pick_shot', {})\n"
          "        res = {}\n"
          "        for key, shot_scores in summ.items():\n"
          "            if key not in cache:\n"
          "                d = self.get_data(key)\n"
          "                cps, picks = d['change_points'][...], d['picks'][...]\n"
          "                cache[key] = [next((i for i, (a, b) in enumerate(cps) if a <= p <= b), len(cps) - 1) for p in picks]\n"
          "            shot_scores = norm_shot_score(list(shot_scores))  # as upstream eval_summary\n"
          "            res[key.split('/')[-1]] = [float(shot_scores[k]) for k in cache[key]]\n"
          "        return res\n\n"
          "    def _gsb_dump(self):  " + MARK, count=1)
    anchor = "            print('     Test F-score avg/max: {0:0.5}/{1:0.5}'.format(val_fscore, max_val_fscore))\n"
    patch(r, "model/VSNet.py", anchor, anchor +
          "            _gsb_cap = self._gsb_perpick(self._gsb_last) if os.environ.get('GSB_CAPTURE') else {}  " + MARK + "\n"
          + _capture_code(12, "_gsb_cap", "self.split_id", "epoch"), count=1)


def cap_summdiff():
    r = "SummDiff"
    patch(r, "model/solver.py", "    def evaluate(self, dataloader=None, test=False):\n",
          "    def _gsb_capture(self, epoch_i):  " + MARK + ": this epoch's predictions (configs/RULES.md)\n"
          "        # an extra evaluation pass: every random state and the cuDNN flags are restored afterwards, so the\n"
          "        # training that follows is the one without the capture\n"
          "        import json, random as _r\n"
          "        _cb = torch.backends.cudnn\n"
          "        _st = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,\n"
          "               np.random.get_state(), _r.getstate(), _cb.deterministic, _cb.benchmark, _cb.enabled)\n"
          "        _was = self.model.training\n"
          "        out = {}\n"
          "        for _l in [self.test_loader] + ([self.val_loader] if os.environ.get('GSB_CAPTURE_VAL') else []):\n"
          "            self.evaluate(dataloader=_l, test=True)\n"
          "            out.update(self._gsb_scores)\n"
          "        torch.set_rng_state(_st[0])\n"
          "        if _st[1] is not None:\n"
          "            torch.cuda.set_rng_state_all(_st[1])\n"
          "        np.random.set_state(_st[2])\n"
          "        _r.setstate(_st[3])\n"
          "        _cb.deterministic, _cb.benchmark, _cb.enabled = _st[4], _st[5], _st[6]\n"
          "        self.model.train(_was)\n"
          "        _d = os.path.join(os.environ['GSB_CAPTURE'], f'split{self.config.split}')\n"
          "        os.makedirs(_d, exist_ok=True)\n"
          "        with open(os.path.join(_d, f'ep{epoch_i:03d}.json'), 'w') as _f:\n"
          "            json.dump({str(k).split('/')[-1]: v for k, v in out.items()}, _f)\n\n"
          "    def evaluate(self, dataloader=None, test=False):\n", count=1)
    anchor = "            self._gsb_log['val_f1'].append(float(val_f1score))\n"
    patch(r, "model/solver.py", anchor, anchor +
          "            if os.environ.get('GSB_CAPTURE'):  " + MARK + "\n"
          "                self._gsb_capture(epoch_i)\n", count=1)


def cap_llmvs():
    r = "LLMVS"
    for ds, rel in (("tvsum", "utils/tvsum_dataset.py"), ("summe", "utils/summe_dataset.py")):
        patch(r, rel, f"        self.split_file = 'dataset/{ds}_splits.json'\n",
              f"        self.split_file = __import__('os').environ.get('GSB_LLMVS_SPLITS', 'dataset/{ds}_splits.json')  {MARK}\n",
              count=1)
    patch(r, "networks/model.py", "        return kTau, sRho\n\n    def validation_epoch_end(self, outs):\n",
          "        if __import__('os').environ.get('GSB_CAPTURE'):  " + MARK + ": the scores of this validation pass\n"
          "            self.__dict__.setdefault('_gsb_cap', {})[str(video_name)] = score.float().cpu().reshape(-1).tolist()\n"
          "        return kTau, sRho\n\n    def validation_epoch_end(self, outs):\n", count=1)
    patch(r, "networks/model.py",
          "        self.log('val_sRho', sRho, on_step=False, on_epoch=True, prog_bar=True)\n\n        torch.cuda.empty_cache()\n",
          "        self.log('val_sRho', sRho, on_step=False, on_epoch=True, prog_bar=True)\n\n        torch.cuda.empty_cache()\n"
          "        _os = __import__('os')  " + MARK + ": one file per validation pass (configs/RULES.md)\n"
          "        if _os.environ.get('GSB_CAPTURE') and self.global_rank == 0 and not self.trainer.sanity_checking:\n"
          "            import json as _gsb_json\n"
          "            _d = _os.path.join(_os.environ['GSB_CAPTURE'], 'split{}'.format(self.config.split_idx))\n"
          "            _os.makedirs(_d, exist_ok=True)\n"
          "            if str(getattr(self.trainer.state.fn, 'value', self.trainer.state.fn)) == 'validate':\n"
          "                _name = 'init.json'\n"
          "            else:\n"
          "                _n = self.__dict__.setdefault('_gsb_nval', {})\n"
          "                _n[self.current_epoch] = _n.get(self.current_epoch, 0) + 1\n"
          "                _name = 'ep{:03d}_v{}.json'.format(self.current_epoch, _n[self.current_epoch])\n"
          "            with open(_os.path.join(_d, _name), 'w') as _f:\n"
          "                _gsb_json.dump(self.__dict__.get('_gsb_cap', {}), _f)\n"
          "        self.__dict__['_gsb_cap'] = {}\n", count=1)


def cap_csta():
    r = "CSTA"
    anchor = "            if np.mean(val_kendalls) > model_selection_kendall and np.mean(val_spears) > model_selection_spear:\n"
    patch(r, "train.py", anchor, _capture_code(12, "_gsb_epoch", "split_id", "epoch") + anchor, count=1)


def cap_vasnet():
    r = "VASNet"
    anchor = "            val_fscore, video_scores = self.eval(self.test_keys)\n"
    patch(r, "main.py", anchor, anchor + _capture_code(12, "self._gsb_last", "self.split_id", "epoch"), count=1)


def cap_gravit():
    r = "GraVi-T"
    f = "tools/train_context_reasoning.py"
    patch(r, f, "def val(val_loader, use_spf, model, device, loss_func):\n",
          "_GSB_CAP = {}  " + MARK + ": the predictions of the last val() pass (GSB_CAPTURE)\n\n\n"
          "def val(val_loader, use_spf, model, device, loss_func):\n", count=1)
    anchor = ("            logits = model(x, edge_index, edge_attr, c)\n"
              "            loss = loss_func(logits, y)\n"
              "            loss_sum += loss.item()\n")
    patch(r, f, anchor, anchor +
          "            if os.environ.get('GSB_CAPTURE'):  " + MARK + ": as the final dump, from this same pass\n"
          "                _GSB_CAP[f'video_{data.g.tolist()[0]}'] = torch.sigmoid(logits.squeeze().cpu()).reshape(-1).tolist()\n",
          count=1)
    anchor = "        loss_val = val(val_loader, cfg['use_spf'], model, device, loss_func_val)\n"
    patch(r, f, anchor, anchor + _capture_code(8, "_GSB_CAP", "int(cfg['split']) - 1", "epoch - 1")
          + "        _GSB_CAP.clear()  " + MARK + "\n", count=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fingerprint":
        print(patch_set_fingerprint())
        sys.exit(0)
    both = lambda *fns: (lambda: [f() for f in fns])
    for name, fn in [("pytorch-vsumm-reinforce", both(dr_dsn, cap_dr_dsn)), ("SUM-GAN-AAE", sum_gan_aae),
                     ("AC-SUM-GAN", ac_sum_gan), ("H-SMAE", both(h_smae, cap_h_smae)),
                     ("SummDiff", both(summdiff, cap_summdiff)), ("LLMVS", both(llmvs, cap_llmvs)),
                     ("PGL-SUM", pgl_sum), ("CSTA", both(csta, cap_csta)), ("VASNet", both(vasnet, cap_vasnet)),
                     ("GraVi-T", both(gravit, cap_gravit))]:
        if not os.path.isdir(os.path.join(TP, name)):
            print(f"[patch] skip {name}: not cloned")
            continue
        print(f"[patch] {name}")
        fn()
    with open(os.path.join(TP, ".gsb_patch_stamp"), "w") as f:
        f.write(patch_set_fingerprint() + "\n")
    print(f"[patch] done (patch set {patch_set_fingerprint()[:12]})")
