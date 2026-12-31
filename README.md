# C2P-RAG

[简体中文](#简体中文) | [English](#english)

## 简体中文

C2P-RAG 是论文 *Beyond Uncertainty: Context-to-Prefix Attention Drawdown for Dynamic Retrieval-Augmented Generation* 中提出的动态检索增强生成方法。它在生成过程中决定何时检索证据，无需额外训练检索控制器。

模型先生成一个候选块，再计算块内各实词对固定上下文的注意力。当注意力相对当前块内的历史峰值下降到触发阈值时，系统回滚到前一个实词的开头，从附近实词构造查询，并利用 BM25 检索到的文档重新生成后续文本。

### 环境安装

使用 Linux、Python 3.10、支持 CUDA 的 NVIDIA GPU，以及可通过 `localhost:9200` 访问的 Elasticsearch 7.17.9。默认设置使用 vLLM 生成文本，并单独加载一个 Transformers 模型实例提取注意力，需为两者预留显存。

```bash
git clone https://github.com/yangc-406/C2P.git
cd C2P
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps beir==2.0.0
```

项目使用 BEIR 的 Elasticsearch 接口。安装时加上 `--no-deps` 可以跳过稠密检索和评估相关的依赖。

### 准备模型、数据和索引

将有权使用的 Meta-Llama-3-8B-Instruct 模型文件放入 `models/Llama-3/`，也可以修改 `config/hotpotqa/config.json`，将 `model_name_or_path` 指向本地模型目录。使用该模型时，路径中需保留 `Llama-3`，代码会据此选择分词器的词边界标记。

仓库仅提供 HotpotQA 配置。将评测数据放在 `data/hotpotqa/hotpotqa-dev.json`。文件为 JSON 数组，每条样本包含 `_id`、`question`、`answer` 和 `context`。配置中的相对路径以仓库根目录为基准，也可以使用绝对路径。

BM25 默认使用名为 `wiki` 的索引，读取 `title` 和 `txt` 字段。可以复用已有的兼容索引，也可以用解压后的 DPR Wikipedia 段落文件 `psgs_w100.tsv` 建索引。**建索引脚本会删除并重建指定名称的索引。** 请使用新的 Elasticsearch 实例，或选择未使用的索引名并同步修改配置中的 `es_index_name`。

```bash
python prep_elastic.py --data_path data/dpr/psgs_w100.tsv --index_name wiki
```

### 运行与评估

```bash
# 在 HotpotQA 上运行推理并评估。
bash run_and_evaluate.sh hotpotqa

# 运行 config/ 下的所有配置。
bash run_all.sh
```

HotpotQA 配置默认将 `sample` 设为 `-1`，运行整个输入文件。首次试跑时可以设为较小的正整数。

每次运行会将配置和预测写入编号目录，例如 `result/hotpotqa/0/`。评估脚本会生成 `result.tsv` 和 `details.txt`。也可以单独运行推理、续跑或评估已有结果。

```bash
python main.py -c hotpotqa
python main.py -c hotpotqa --resume
python evaluate_.py --dir result/hotpotqa/0
```

### 检索抑制（RS）

RS 默认关闭。可以在 `config/hotpotqa/config.json` 中把 `retrieval_suppression` 设为 `true` 或 `false`。命令行指定的开关优先于配置文件。

```bash
bash run_and_evaluate.sh hotpotqa --rs
bash run_and_evaluate.sh hotpotqa --no-rs
```

RS 沿用首次检索的触发条件。后续检索要求自上次检索后至少接受 12 个实词，并在同一候选块内有连续 2 个实词达到原回撤阈值的 1.5 倍。每题最多检索 2 次。运行目录中的 `config.json` 会记录生效的设置。续跑时请使用同一设置。

### 源码结构

| 文件 | 用途 |
| --- | --- |
| `main.py` | 加载数据集、运行推理和保存输出 |
| `generate.py`、`signal_extractor.py` | 块生成、注意力回撤检测和回滚 |
| `retriever.py`、`prep_elastic.py` | BM25 检索和 Wikipedia 索引构建 |
| `data.py`、`evaluate_.py` | 数据集适配和评估 |
| `config/hotpotqa/config.json` | HotpotQA 运行配置 |

## English

C2P-RAG implements the method described in *Beyond Uncertainty: Context-to-Prefix Attention Drawdown for Dynamic Retrieval-Augmented Generation*. It decides when to retrieve evidence during generation without an additional trained controller.

The generator drafts a block and measures how much its content words attend to the fixed context. If that attention drops sufficiently from its running peak within the block, C2P-RAG rolls back to the start of the preceding content word, builds a query from nearby content words, and regenerates the continuation with BM25 evidence.

### Setup

Use Linux, Python 3.10, a CUDA-capable NVIDIA GPU, and Elasticsearch 7.17.9 accessible on `localhost:9200`. The default setup uses vLLM for generation and a separate Transformers model instance to extract attention, so allow GPU memory for both.

```bash
git clone https://github.com/yangc-406/C2P.git
cd C2P
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps beir==2.0.0
```

Only BEIR's Elasticsearch wrapper is used. Installing BEIR with `--no-deps` skips its unrelated dense retrieval and evaluation dependencies.

### Prepare the model, data, and index

Place an authorized local copy of Meta-Llama-3-8B-Instruct in `models/Llama-3/`, or set `model_name_or_path` in `config/hotpotqa/config.json` to your local model directory. Keep `Llama-3` in the path for this model, since the implementation uses it to select the model's word boundary marker.

The repository includes only the HotpotQA configuration. Save the evaluation data at `data/hotpotqa/hotpotqa-dev.json` as a JSON array with `_id`, `question`, `answer`, and `context` in each example. Paths in the configuration are relative to the repository root unless given as absolute paths.

The default BM25 index is `wiki`, with `title` and `txt` fields. Use an existing compatible index or build one from the decompressed DPR Wikipedia passages file, `psgs_w100.tsv`. **The indexing script deletes and recreates the named index.** Run it against a fresh Elasticsearch instance or choose an unused index name and set `es_index_name` to match.

```bash
python prep_elastic.py --data_path data/dpr/psgs_w100.tsv --index_name wiki
```

### Run and evaluate

```bash
# Generate and evaluate on HotpotQA.
bash run_and_evaluate.sh hotpotqa

# Run all configurations under config/.
bash run_all.sh
```

The HotpotQA configuration sets `sample` to `-1` by default to run the full input file. Use a small positive number for a short first run.

Each run writes its configuration and predictions to a numbered directory such as `result/hotpotqa/0/`. The evaluator adds `result.tsv` and `details.txt`. To run generation, resume it, or score an existing run separately:

```bash
python main.py -c hotpotqa
python main.py -c hotpotqa --resume
python evaluate_.py --dir result/hotpotqa/0
```

### Retrieval suppression (RS)

RS is off by default. Set `retrieval_suppression` to `true` or `false` in `config/hotpotqa/config.json`. Command-line flags override the saved input setting.

```bash
bash run_and_evaluate.sh hotpotqa --rs
bash run_and_evaluate.sh hotpotqa --no-rs
```

RS keeps the first retrieval trigger unchanged. A later retrieval requires at least 12 accepted content words since the last retrieval and two consecutive content words in the same candidate block with a drawdown at least 1.5 times the base threshold. RS caps retrieval at two calls per question. Each run records the effective setting in its `config.json`. Use the same setting when resuming.

### Source layout

| File | Role |
| --- | --- |
| `main.py` | Dataset loading, inference, and run output |
| `generate.py`, `signal_extractor.py` | Block generation, attention drawdown detection, and rollback |
| `retriever.py`, `prep_elastic.py` | BM25 retrieval and Wikipedia indexing |
| `data.py`, `evaluate_.py` | Benchmark adapters and scoring |
| `config/hotpotqa/config.json` | HotpotQA settings |
