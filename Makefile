# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Setup: environments, third-party repositories at pinned commits with patches, data links, model assets,
# and the evaluator gate check. Linux; run `make all`, or the targets one by one.

.DEFAULT_GOAL := setup
SHELL := /bin/bash

VENV := .venv
BIN  := $(VENV)/bin
PY   ?= python3
UV   ?= $(HOME)/.local/bin/uv
GSB_DATA_ROOT ?= $(CURDIR)/datasets
export HF_HOME := $(CURDIR)/hf_cache

REPOS := \
  pytorch-vsumm-reinforce,https://github.com/KaiyangZhou/pytorch-vsumm-reinforce,041606fec8e2ba7f4c4900064a76d965a473e53c \
  SUM-GAN-AAE,https://github.com/e-apostolidis/SUM-GAN-AAE,3bced18d30f04e74e2189601b30ad5d170758250 \
  AC-SUM-GAN,https://github.com/e-apostolidis/AC-SUM-GAN,61571eb2850436c219efc9ca26c65b5a09e8e94d \
  H-SMAE,https://github.com/wzq0214/H-SMAE,1be79839a823a857acb2cbe84625133923082eb3 \
  SummDiff,https://github.com/Kwanseok-K/SummDiff,1d4b8ae7b69a8c8e536712af70c9bf168d8fd77a \
  LLMVS,https://github.com/mlee47/LLMVS,417b35bf4704a701d849feeef3b6277ab907a85c \
  videoxum,https://github.com/jylins/videoxum,11bd4fe3fb51b7dc804dd1519a4914f67bff60df \
  V2Xum-LLM,https://github.com/hanghuacs/V2Xum-LLM,6b7c06d02faeff0c31ea8cfaa916219244abe5c8 \
  PGL-SUM,https://github.com/e-apostolidis/PGL-SUM,81d0d6d0ee0470775ad759087deebbce1ceffec3 \
  CSTA,https://github.com/thswodnjs3/CSTA,b070f7d910b227e040dad66ec9f18b60dac5ea3d \
  VASNet,https://github.com/ok1zjf/VASNet,c3787531486f74789dc5e92758edf51e24f56e6d \
  GraVi-T,https://github.com/IntelLabs/GraVi-T,204e29f3d2fdd3aab6cdca48a1a798c66c2a625b

.PHONY: all setup deps doctor gpu-cuda uv third-party patch data-links envs env-mllm env-llmvs env-videoxum jre \
        assets assets-mllm assets-mllm32 assets-llava assets-refs assets-llmvs assets-videoxum check clean

all: setup third-party data-links envs assets check

setup: deps doctor

deps:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip wheel
	$(BIN)/pip install -r requirements.txt

doctor:
	@echo "[doctor] python : $$($(BIN)/python -V 2>&1)"
	@(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "nvidia-smi not available")
	@$(BIN)/python -c "import torch; print('[doctor] torch', torch.__version__, '| cuda build', torch.version.cuda, '| available:', torch.cuda.is_available())" \
	  || echo "[doctor] TORCH IMPORT FAILED"

CUDA ?= cu126
gpu-cuda:
	$(BIN)/pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/$(CUDA)
	@$(MAKE) --no-print-directory doctor

uv:
	@test -x $(UV) || (curl -LsSf https://astral.sh/uv/install.sh | sh)
	@$(UV) --version

third-party:
	@mkdir -p third_party
	@: > third_party/COMMITS.txt
	@for r in $(REPOS); do \
		IFS=',' read -r name url sha <<< "$$r"; \
		if [ ! -d "third_party/$$name/.git" ]; then echo "[make] cloning $$name"; git clone -q "$$url" "third_party/$$name"; fi; \
		if [ "$$(git -C third_party/$$name rev-parse HEAD)" != "$$sha" ]; then \
			git -C "third_party/$$name" checkout -q "$$sha" || exit 1; fi; \
		echo "[make] $$name @ $$(git -C third_party/$$name rev-parse --short HEAD)"; \
		echo "$$name $$(git -C third_party/$$name rev-parse HEAD) $$url" >> third_party/COMMITS.txt; \
	done
	@$(MAKE) --no-print-directory patch

patch:
	$(BIN)/python third_party_patches/apply_patches.py
	@for d in third_party/*/; do echo "[make] $$(basename $$d): $$(git -C $$d diff --shortstat | sed 's/^ *//')"; done

data-links:
	$(BIN)/python third_party_patches/prepare_data.py --data_root $(GSB_DATA_ROOT)

envs: env-mllm env-llmvs env-videoxum

env-mllm:
	$(PY) -m venv .venv-mllm
	.venv-mllm/bin/pip install --upgrade pip wheel
	.venv-mllm/bin/pip install torch torchvision "transformers>=4.49.0,<5" accelerate "qwen-vl-utils[decord]==0.0.10" \
	    bitsandbytes opencv-python-headless h5py scipy numpy "huggingface_hub[cli]"

env-llmvs: uv
	$(UV) python install 3.8
	$(UV) venv --python 3.8 .venv-llmvs
	VIRTUAL_ENV=.venv-llmvs $(UV) pip install --index-strategy unsafe-best-match -r third_party/LLMVS/requirements.txt
	VIRTUAL_ENV=.venv-llmvs $(UV) pip install h5py==3.11.0

env-videoxum: uv
	$(UV) python install 3.8
	$(UV) venv --python 3.8 .venv-videoxum
	VIRTUAL_ENV=.venv-videoxum $(UV) pip install "setuptools<70"
	VIRTUAL_ENV=.venv-videoxum $(UV) pip install torch==1.10.1 torchvision==0.11.2 --index-url https://download.pytorch.org/whl/cu111
	VIRTUAL_ENV=.venv-videoxum $(UV) pip install -r third_party/videoxum/requirements.txt ruamel.yaml==0.17.21 \
	    scikit-learn opencv-python-headless scipy pandas ftfy regex tqdm "git+https://github.com/openai/CLIP.git"
	cd third_party/videoxum/pycocoevalcap && VIRTUAL_ENV=../../../.venv-videoxum $(UV) pip install -e .

jre:
	mkdir -p tools/jre
	curl -fsSL "https://api.adoptium.net/v3/binary/latest/11/ga/linux/x64/jre/hotspot/normal/eclipse" \
	    | tar -xz -C tools/jre --strip-components=1
	tools/jre/bin/java -version

assets: assets-mllm assets-mllm32 assets-llava assets-refs assets-llmvs assets-videoxum

HF := .venv-mllm/bin/hf

assets-mllm:
	$(HF) download Qwen/Qwen2.5-VL-7B-Instruct

assets-mllm32:
	$(HF) download Qwen/Qwen2.5-VL-32B-Instruct

assets-llava:
	$(HF) download llava-hf/llava-onevision-qwen2-7b-ov-hf

assets-refs:
	$(BIN)/pip install torch-geometric
	TORCH_HOME=$(CURDIR)/torch_cache $(BIN)/python -c "from torchvision.models import GoogLeNet_Weights as W; W.IMAGENET1K_V1.get_state_dict(progress=False); print('[assets] GoogLeNet ImageNet weights cached')"

assets-llmvs:
	$(HF) download llava-hf/llava-1.5-7b-hf
	$(HF) download meta-llama/Llama-2-13b-chat-hf

assets-videoxum:
	@X=third_party/videoxum; mkdir -p $$X/dataset/ActivityNet/anno $$X/dataset/ActivityNet/feat $$X/outputs/blip $$X/outputs/vt_clipscore ckpt/vtsum_blip; \
	$(HF) download jylins/videoxum --repo-type dataset --local-dir ckpt/videoxum_hf && \
	cp ckpt/videoxum_hf/*_videoxum.json $$X/dataset/ActivityNet/anno/ && \
	for z in blip:blip_feat vt_clipscore:vt_clip_feat; do \
		dst=$${z%%:*}; zip=$${z##*:}; \
		if [ ! -d "$$X/dataset/ActivityNet/feat/$$dst" ]; then \
			rm -rf ckpt/unzip_$$dst && mkdir -p ckpt/unzip_$$dst && unzip -q ckpt/videoxum_hf/$$zip.zip -d ckpt/unzip_$$dst && \
			npzdir=$$(dirname "$$(find ckpt/unzip_$$dst -name '*.npz' -print -quit)") && \
			mv "$$npzdir" "$$X/dataset/ActivityNet/feat/$$dst" && rm -rf ckpt/unzip_$$dst; fi; \
		echo "[assets] feat/$$dst: $$(ls $$X/dataset/ActivityNet/feat/$$dst | wc -l) files"; \
	done && \
	$(HF) download jylins/vtsum_blip --local-dir ckpt/vtsum_blip && \
	ln -sf "$(CURDIR)/ckpt/vtsum_blip/vt_clip.pth" $$X/outputs/vt_clipscore/vt_clip.pth && \
	(test -f $$X/outputs/blip/model_base_capfilt_large.pth || curl -L -o $$X/outputs/blip/model_base_capfilt_large.pth \
	   https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_capfilt_large.pth) && \
	.venv-videoxum/bin/python -c "from transformers import BertTokenizer; BertTokenizer.from_pretrained('bert-base-uncased'); \
	    print('[assets] bert-base-uncased tokenizer cached')"

check:
	$(BIN)/python eval/check_anchors.py --data_root $(GSB_DATA_ROOT) --repo .

clean:
	rm -rf $(VENV) .venv-mllm .venv-llmvs .venv-videoxum
