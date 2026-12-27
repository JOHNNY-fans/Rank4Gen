# Rank4Gen

**Rank4Gen: RAG-Preference-Aligned Document Set Selection and Ranking**

Rank4Gen selects and orders a set of documents for a retrieval-augmented generation (RAG) system. The ranker uses the query, the candidate documents and a description of the target generator. The generator then answers the query using the selected documents.

<div align="center">
  <img src="figure/rank4gen_framework.png" alt="Rank4Gen training and inference framework">
</div>

[Run the sample](#run-the-sample) · [Python demo](#python-demo) · [Training](#training) · [Resources](#resources) · [Citation](#-citation)

## Run the sample

The [sample file](evaluation/input/sampled_data.jsonl) contains five English questions with 30 candidate documents each. Use it to check the pipeline from ranking through answer evaluation. The full paper benchmarks require their own evaluation inputs and settings.

| Stage | Input | Output |
| --- | --- | --- |
| Rank | Five questions and their candidates | `runs/index/selected.jsonl` |
| Generate | Selected documents in ranked order | `runs/index/sampled_data-Qwen2.5-7B-Instruct.jsonl` |
| Evaluate | Answers and references | EM, F1 and count on stdout |

**Verification scope.** The CPU scoring check and the batch and demo clients were exercised with the sample data. The clients used real tokenizers and local HTTP servers replaying saved outputs. Running the checkpoints with vLLM still requires GPU validation.

### 1. Set up the client

Run the commands in Bash on Linux with Python 3.12. After cloning, start every terminal in the repository root. Keep the client environment active for downloads, evaluation and the Python demo.

```bash
git clone https://github.com/JOHNNY-fans/Rank4Gen.git
cd Rank4Gen
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install transformers==4.57.1 openai==1.109.1 'httpx[socks]==0.28.1' \
  modelscope==1.31.0 huggingface_hub==0.36.0 'setuptools<81' \
  tqdm==4.67.1 tabulate==0.9.0 'jinja2>=3.1'
```

The client only loads tokenizers and configuration files. A Transformers warning about missing model backends is expected in this environment. Keep the server separate. The full [requirements file](requirements.txt) includes training packages and pins PyTorch 2.7.1, which conflicts with the PyTorch 2.8.0 dependency of the vLLM 0.11.0 Linux GPU wheel.

**Optional CPU check.** Score the [saved Qwen3-8B responses](evaluation/downstream_results/test-Qwen3-8B.jsonl) before downloading any models. The ranker and method flags here are display labels because the saved rows do not identify them.

```bash
python evaluation/evaluate.py \
  --result_file evaluation/downstream_results/test-Qwen3-8B.jsonl \
  --ranker unknown --method unknown --downstream_model Qwen3-8B \
  --dataset_name sampled_data
```

Expect **EM 60%, F1 80%, Count 5** for this file only. The live example below uses a different generator.

### 2. Download the public checkpoints

The example pairs the index-specific DPO ranker listed under [Resources](#resources) with [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). The sample is already in the repository. You can skip the training datasets.

```bash
python - <<'PY'
from modelscope import snapshot_download as download_ranker
from huggingface_hub import snapshot_download as download_generator

download_ranker("JohnnyFan/Rank4Gen-DPO-Qwen3-8B-index", local_dir="models/ranker")
download_generator("Qwen/Qwen2.5-7B-Instruct", local_dir="models/generator")
PY
```

Use the same directories on the client and server so the tokenizers match the weights. The scripts enable `trust_remote_code` when loading tokenizer or configuration files. Use trusted checkpoints.

### 3. Start the two servers

Install [vLLM](https://docs.vllm.ai/en/v0.11.0/serving/openai_compatible_server.html) once in a separate environment on a compatible GPU host. The commands below assume both servers are local and each GPU has enough memory for its model and context.

```bash
python3.12 -m venv .serve
.serve/bin/python -m pip install vllm==0.11.0 transformers==4.57.1 \
  openai==1.109.1 'httpx[socks]==0.28.1'
```

**Terminal A** runs the ranker on GPU 0.

```bash
CUDA_VISIBLE_DEVICES=0 .serve/bin/vllm serve models/ranker \
  --host 127.0.0.1 --port 8800 --served-model-name Rank4Gen \
  --max-model-len 40960
```

**Terminal B** runs the generator on GPU 1.

```bash
CUDA_VISIBLE_DEVICES=1 .serve/bin/vllm serve models/generator \
  --host 127.0.0.1 --port 8801 --served-model-name Qwen2.5-7B-Instruct \
  --max-model-len 32768
```

**Client terminal.** Wait for each server to respond and check the model IDs. Port 8800 should list `Rank4Gen` and port 8801 should list `Qwen2.5-7B-Instruct`.

```bash
curl -fsS http://127.0.0.1:8800/v1/models
curl -fsS http://127.0.0.1:8801/v1/models
```

With **one GPU**, start only A, check port 8800 and complete step 4. Stop A to free GPU memory, run B with `CUDA_VISIBLE_DEVICES=0`, check port 8801 and continue with step 5. The Python demo needs both endpoints available during the same call.

### 4. Select and rank documents

Run [inference.py](evaluation/inference.py) in the client terminal. It passes `--api_url` directly to the OpenAI client, so include `/v1`. The description path is relative to the working directory. The value of `--downstream_model` selects a key in the [English descriptions](evaluation/model_descriptions/model_descriptions.json).

```bash
python evaluation/inference.py \
  --input evaluation/input/sampled_data.jsonl \
  --lang en --mode index --seed 42 \
  --desc_file_en evaluation/model_descriptions/model_descriptions.json \
  --downstream_model Qwen2.5-7B-Instruct \
  --tokenizer_path models/ranker --model_name Rank4Gen \
  --api_url http://127.0.0.1:8800/v1 \
  --output_path runs/index/selected.jsonl
```

Check for five distinct sample IDs, zero skipped API calls and nonempty selections. An unparseable ranking can still produce a row with an empty document list.

```bash
python - <<'PY'
import json
with open("runs/index/selected.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]
assert len(rows) == len({r["id"] for r in rows}) == 5
for row in rows:
    ids = [doc["id"] for doc in row["documents"]]
    print(row["id"], ids)
    assert ids, f"Empty selection for {row['id']}"
PY
```

- For custom JSONL, provide a unique nonempty `id` or `sample_id`, a `query`, a nonempty `answers` list of strings and `documents` with unique numeric IDs and `text`. The ranker writes the first stripped reference to `std_answer`.
- The parser extracts bracketed numeric IDs in order, removes duplicates and maps known IDs to the original document text. The output retains `id`, `query` and `source`, with an empty `answer` for the next step.
- To try snapshot mode, download the dual-mode `JohnnyFan/Rank4Gen-DPO-Qwen3-8B` into a separate directory. Restart A and point `--tokenizer_path` at the same new directory. Use `--mode snapshot`, change `runs/index` to `runs/snapshot` throughout and label the evaluation `--method snapshot`. Snapshot previews are parsed back into the same document format.

### 5. Generate answers

[downstream_model_test.py](evaluation/downstream_model_test.py) uses all selected documents in order, subject to its prompt budget. It accepts an HTTP base URL ending in `/v1` or adds that suffix to a bare HTTP endpoint. Use a short served model name because it also becomes part of the filename.

```bash
python evaluation/downstream_model_test.py \
  --data_path runs/index/selected.jsonl \
  --output_dir runs/index --dataset_name sampled_data \
  --model_name Qwen2.5-7B-Instruct --model_path models/generator \
  --api_endpoint http://127.0.0.1:8801/v1 \
  --lang en --temperature_list 0
```

The output is `{output_dir}/{dataset_name}-{model_name}.jsonl`. Check coverage before scoring. The CLI can exit normally even when a request failed.

```bash
python - <<'PY'
import json
from collections import Counter

def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

samples = read("evaluation/input/sampled_data.jsonl")
results = read("runs/index/sampled_data-Qwen2.5-7B-Instruct.jsonl")
print(Counter(r["status"] for r in results))
assert Counter(r["id"] for r in results) == Counter(r["id"] for r in samples)
for row in results:
    assert row["status"] == "success" and row["answer"].strip(), row["id"]
PY
```

### 6. Score the answers

```bash
python evaluation/evaluate.py \
  --result_file runs/index/sampled_data-Qwen2.5-7B-Instruct.jsonl \
  --ranker Rank4Gen --method index \
  --downstream_model Qwen2.5-7B-Instruct --dataset_name sampled_data
```

[evaluate.py](evaluation/evaluate.py) compares `answer` with `std_answer` and prints EM and F1 as percentages plus a count. The five sample rows have no source label, so expect one row named `sampled_data` with `Count = 5` after a complete run. If any successful row has a nonempty `source`, the script groups by source instead.

**Retries and missing rows.** Both batch scripts resume by ID. Ranker API failures and downstream `failed_connection` rows are omitted, so rerun the affected stages to fill missing IDs. The generator retains `failed_parsing` and `failed_all_attempts` rows and skips them on resume. These rows score zero. Inspect `final_prompt`, `raw-response` or `error` when available. The parser expects `Answer:` or `**Answer:**`. Use fresh output paths to retry retained failures, replace empty rankings or change model settings.

**Context limits.** The ranker budgets 40,960 tokens including 4,096 for output. For this generator the downstream script infers a 32,768-token context, reserves 8,192 tokens for budgeting and requests at most 2,048 output tokens per call. If you lower a server limit, check prompt lengths against that limit before running larger inputs.

## Python demo

Use [evaluation/demo.py](evaluation/demo.py) from the repository root with both services running. The [notebook](evaluation/demo.ipynb) uses `from demo import ...` when launched inside `evaluation/`. This repository does not ship a `rank4gen.demo` module.

```bash
python - <<'PY'
import json
from evaluation.demo import Rank4GenDemo, Rank4GenDemoConfig

cfg = Rank4GenDemoConfig(
    ranker_api_base="http://127.0.0.1:8800/v1",
    ranker_model="Rank4Gen",
    ranker_tokenizer_path="models/ranker",
    lang="en",
    mode="index",
    desc_file_en="evaluation/model_descriptions/model_descriptions.json",
    downstream_model_for_ranker_desc="Qwen2.5-7B-Instruct",
    downstream_api_base="http://127.0.0.1:8801/v1",
    downstream_model="Qwen2.5-7B-Instruct",
    downstream_model_path="models/generator",
)
with open("evaluation/input/sampled_data.jsonl", encoding="utf-8") as f:
    sample = json.loads(next(f))
out = Rank4GenDemo(cfg).run(sample["query"], sample["documents"])
print("Parsed IDs", out["ranked_ids"])
print("Selected IDs", [d["id"] for d in out["selected_docs"]])
print(out["status"], out["answer"])
PY
```

## Training

The [SFT script](code/SFT/run-Rank4Gen-SFT-8B-Qwen3.sh) is a Megatron template. Configure the model, dataset and Megatron paths, GPU layout and a valid free `MASTER_PORT` such as `29500` before use. Its default `88888` is outside the valid port range. The [DPO script](code/DPO/run-Rank4Gen-DPO-8B-Qwen3.sh) is empty in this revision. The released DPO data and checkpoints are listed below.

## Resources

### 📦 Models

| Model | Description |
|:---------|:------------|
| [**Rank4Gen-DPO-Qwen3-8B**](https://modelscope.cn/models/JohnnyFan/Rank4Gen-DPO-Qwen3-8B) | Built on Qwen3-8B with full SFT + DPO training, supporting both `/index` mode and snapshot mode. |
| [**Rank4Gen-SFT-Qwen3-8B**](https://modelscope.cn/models/JohnnyFan/Rank4Gen-SFT-Qwen3-8B) | Built on Qwen3-8B with supervised fine-tuning (SFT) only, without DPO optimization. |
| [**Rank4Gen-DPO-Qwen3-8B-index**](https://modelscope.cn/models/JohnnyFan/Rank4Gen-DPO-Qwen3-8B-index) | Built on Qwen3-8B with full SFT + DPO training, optimized specifically for `/index` mode inference. |
| [**Rank4Gen-SFT-Qwen3-8B-index**](https://modelscope.cn/models/JohnnyFan/Rank4Gen-SFT-Qwen3-8B-index) | Built on Qwen3-8B with SFT-only training, tailored for `/index` mode usage. |

### 📂 Datasets

We provide the training data used during the Rank4Gen experimental process.

| Dataset                                                                                           | Description                                                                                                                                                                                                                                                        |
| :------------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [**PRISM_13K**](https://huggingface.co/datasets/Johnnyfans/PRISM_13K)   | The raw dataset used in the experiments of the paper |
| [**Rank4Gen-SFT-dataset**](https://huggingface.co/datasets/Johnnyfans/Rank4Gen-SFT-dataset)   | Supervised fine-tuning (SFT) datasets based on PRISM_13K  |
| [**Rank4Gen-DPO-dataset**](https://huggingface.co/datasets/Johnnyfans/Rank4Gen-DPO-dataset) | DPO datasets based on PRISM_13K |

---

## 📄 License

This project is released under the license in `LICENSE`.

---

## 📚 Citation

If you use Rank4Gen in your research, please cite the [EMNLP 2026 Findings paper](https://aclanthology.org/2026.findings-emnlp.942/):

```bibtex
@inproceedings{fan-etal-2026-rank4gen,
    title = "{R}ank4{G}en: {RAG}-Preference-Aligned Document Set Selection and Ranking",
    author = "Fan, Yongqi and Chu, Yuxiang and Xia, Zhentao and Chen, Xiaoyang and
              Liu, Jie and Liang, Haijin and Ma, Jin and He, Ben and Sun, Yingfei and
              Zhai, Jie and Ye, Dezhi and Ruan, Tong",
    editor = "Lee, Hung-Yi and Dev, Sunipa and Li, Jessy and Elliott, Desmond",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-emnlp.942/",
    doi = "10.18653/2026.findings-emnlp.942",
    pages = "19847--19875"
}
```
