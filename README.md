# Rank4Gen

## Introduction

Welcome to **Rank4Gen** 🎉  
We propose **Rank4Gen**: *RAG-Preference-Aligned Document Set Selection and Ranking*.

<div align="center">
  <img src="figure/rank4gen_framework.png">
</div>

---

## 📦 Installation

Clone this repository and install dependencies:

```bash
git clone this repository
cd Rank4Gen
pip install -r requirements.txt
````

---

## 📁 Repository Structure

```
Rank4Gen/
  code/                         # training scripts (SFT / DPO)
  evaluation/
    inference.py                # ranker inference (select & rank docs)
    downstream_model_test.py    # downstream QA inference (RAG answering)
    evaluate.py                 # evaluation metrics (EM/F1)
    input/
      sampled_data.jsonl        # example test file (provided)
    selected_results/           # ranker-selected docs output
    downstream_results/         # downstream QA outputs
    model_descriptions/         # downstream model preference descriptions
  figure/                       
  LICENSE
  README.md
  requirements.txt
```

---

## 🚀 Quick Start: Example (Ranker → Generator)

```python
from rank4gen.demo import Rank4GenDemo, Rank4GenDemoConfig

# 1) Configure endpoints and model paths
cfg = Rank4GenDemoConfig(
    # Ranker
    ranker_api_base="http://127.0.0.1:8800/v1",
    ranker_model="Rank4Gen",
    ranker_tokenizer_path="/path/to/ranker_tokenizer_or_model",
    lang="en",
    mode="index",
    downstream_model_for_ranker_desc="Qwen2.5-7B-Instruct",  # used in Ranker system prompt

    # Downstream Generator
    downstream_api_base="http://127.0.0.1:8801/v1",
    downstream_model="Qwen2.5-7B-Instruct",
    downstream_model_path="/path/to/downstream_hf_model",
)

demo = Rank4GenDemo(cfg)

# 2) One sample (same format as evaluation/input/*.jsonl)
sample = {
    "query": "On what day, month, and year was Ila Pant (an Indian politician) born?",
    "answers": ["10 March 1938"],
    "documents": [
        {
            "title": "Ila Pant",
            "text": "ila pant... (born 10 march 1938) ... born in nainital district ... on 10 march 1938 ...",
            "is_supporting": True,
            "id": "1",
        },
        {
            "title": "Sardar Vallabhbhai Patel death anniversary: Interesting facts about the Iron Man of India",
            "text": "sardar vallabhbhai patel death anniversary ...",
            "is_supporting": False,
            "id": "2",
        }
        # ... (other docs)
    ],
}

query = sample["query"]
documents = sample["documents"]

# 3) Run end-to-end: Ranker selects a set of docs -> Downstream answers using selected set
out = demo.run(query, documents)

print("Selected IDs (ordered):", out["ranked_ids"]) # ['1', '21', '22']
print("Downstream Generator Answer:", out["answer"]) # Ila Pant was born on 10 March 1938.
```

---

## 🚀 Evaluation Pipeline

The evaluation pipeline consists of **three steps**:

1. **Run the Ranker** to select a subset of documents for each query
2. **Run the downstream generator** to answer the query based on selected docs
3. **Compute EM/F1** based on downstream answers

We provide an example dataset at:

```
evaluation/input/sampled_data.jsonl
```

---

## 0️⃣ Start an OpenAI-Compatible Server (vLLM)

Both the ranker inference script and the downstream QA script assume an **OpenAI-compatible** endpoint (`/v1/chat/completions`).
You can host your model with vLLM like this:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/Rank4Gen \
  --served-model-name Rank4Gen \
  --port 8800
```

Then your API base URL is:

```text
http://127.0.0.1:8800/v1
```

> If you run ranker and downstream model on different servers, start two vLLM servers with different `--port` and `--served-model-name`.

---

## 1️⃣ Ranker Inference (Document Selection & Ranking)

This step reads the test dataset (`jsonl`) and calls your deployed **Ranker** model to output selected document ids, then maps them back to original document texts.

### Input (example)

Each line in `evaluation/input/sampled_data.jsonl` follows:

```json
{
  "id": "...",
  "query": "...",
  "answers": ["..."],
  "documents": [
    {"id": 1, "text": "..."},
    {"id": 2, "text": "..."}
  ]
}
```

### Run

```bash
python evaluation/inference.py \
  --input evaluation/input/sampled_data.jsonl \
  --lang en \
  --mode index|snapshot \
  --tokenizer_path /path/to/ranker_tokenizer_or_model \
  --model_name Rank4Gen \
  --api_url http://127.0.0.1:8800/v1 \
  --downstream_model default \
  --output_path evaluation/selected_results/sampled_data.selected.jsonl
```

### Output (downstream-ready)

`evaluation/selected_results/sampled_data.selected.jsonl` will contain:

```json
{
  "id": "...",
  "query": "...",
  "std_answer": "...",
  "documents": [
    {"id": 3, "text": "..."},
    {"id": 7, "text": "..."}
  ],
  "answer": ""
}
```

---

## 2️⃣ Downstream QA Inference (Answer Generation)

This step calls the downstream generator to produce answers conditioned on the **selected documents**.

### Run

```bash
python evaluation/downstream_model_test.py \
  --data_path evaluation/selected_results/sampled_data.selected.jsonl \
  --output_dir evaluation/downstream_results \
  --dataset_name sampled_data \
  --model_name downstream_model_name \
  --api_endpoint http://127.0.0.1:8800 \
  --model_path /path/to/downstream_hf_model
```

### Output

The script writes a JSONL file to:

```
evaluation/downstream_results/sampled_data-downstream_model_name-all.jsonl
```

Each line includes:

* the final prompt used (`final_prompt`)
* raw model output (`raw-response`)
* parsed `answer`
* status (`success`, `failed_parsing`, `failed_all_attempts`)

---

## 3️⃣ Evaluate EM/F1 (Answer Quality)

Finally, compute EM/F1 on downstream answers:

```bash
python evaluation/evaluate.py \
  --result_file evaluation/downstream_results/sampled_data-downstream_model_name-all.jsonl \
  --ranker Rank4Gen \
  --method index \
  --downstream_model downstream_model_name \
  --dataset_name sampled_data
```

### Output Format (Console Table)

The evaluation script prints a compact table:

* Ranker
* Method
* Downstream_Model
* DatasetName
* EM / F1

---

## 🧪 Training Scripts (SFT / DPO)

Training scripts are provided under:

```
code/
  SFT/
  DPO/
```

Each folder contains runnable `.sh` scripts to reproduce training.

---

## Resources

The resources will be released publicly after the review period.

### 📦 Models
| Model | Description |
|:---------|:------------|
| [**Rank4Gen-DPO-Qwen3-8B**](https://modelscope.cn/models/JohnnyFan/Rank4Gen-DPO-Qwen3-8B) | Built on Qwen3-8B with full SFT + DPO training, supporting both `/index` mode and snapshot mode. |
| [**Rank4Gen-SFT-Qwen3-8B**](https://modelscope.cn/models/JohnnyFan/Rank4Gen-SFT-Qwen3-8B) | Built on Qwen3-8B with supervised fine-tuning (SFT) only, without DPO optimization. |
| [**Rank4Gen-DPO-Qwen3-8B-index**](https://modelscope.cn/models/JohnnyFan/Rank4Gen-DPO-Qwen3-8B-index) | Built on Qwen3-8B with full SFT + DPO training, optimized specifically for `/index` mode inference. |
| [**Rank4Gen-SFT-Qwen3-8B-index**](https://modelscope.cn/models/JohnnyFan/Rank4Gen-SFT-Qwen3-8B-index) | Built on Qwen3-8B with SFT-only training, tailored for `/index` mode usage. |

Additional, stronger models will be released progressively. *To be released soon...*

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
