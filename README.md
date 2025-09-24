# Context-Aware Decoding

This repository implements a new method for reducing hallucinations in LLM generated summaries by modifying the softmax function and the token distribution. It explores and implements existing methods like [Context-Aware Decoding (CAD)](https://arxiv.org/pdf/2305.14739) and [DoLa (Decoding by Contrasting Layers)](https://arxiv.org/pdf/2309.03883). The codebase currently supports multi-GPU inference for various language models.

## Overview

The repository contains three main decoding approaches:

1. **Context-Aware Decoding (CAD)** - `cad.py` - Implements context-aware decoding with distributed inference
2. **DoLa (Decoding by Contrasting Layers)** - `dola.py` - Implements the DoLa decoding method
3. **Enhanced Context-Aware Decoding** - `main.py` - Novel approach that combines CAD components with DoLa-inspired layer selection for improved performance.

## Datasets

This project evaluates the decoding methods on two standard summarization datasets:

- **[CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail)** - A dataset of news articles from CNN and Daily Mail with human-written summaries.
- **[XSum](https://huggingface.co/datasets/EdinburghNLP/xsum)** - A dataset of BBC news articles with single-sentence summaries.

For evaluation purposes, a subset of 300 samples from each dataset is used to assess the performance of the different decoding approaches. The subset samples are present within the ./eval/ directory.

## Results

The following tables show the performance comparison of different decoding methods across various language models on summarization tasks:

### CNN/DailyMail Results

| Model | Decoding Method | factKB | rougeL | bert-Precision |
|-------|----------------|--------|--------|----------------|
| **Huggyllama Llama-7B** | Default | 83.55% | 24.11% | 87.66% |
| | CAD | 89.27% | 30.16% | 91.34% |
| | DoLa | 91.88% | 26.70% | 89.43% |
| | Proposed | 93.42% | 31.40% | 91.88% |
| **Llama3.1 8B** | Default | 71.93% | 23.69% | 87.07% |
| | CAD | 82.12% | 25.63% | 90.63% |
| | DoLa | 93.08% | 33.78% | 91.78% |
| | Proposed | 93.18% | 30.56% | 92.23% |
| **Gemma 7B** | Default | 42.14% | 20.08% | 85.15% |
| | CAD | 67.17% | 25.04% | 87.96% |
| | DoLa | 61.93% | 16.20% | 78.69% |
| | Proposed | 71.04% | 25.22% | 88.29% |
| **Mistral 7B v0.1** | Default | 80.59% | 26.44% | 88.84% |
| | CAD | 91.13% | 32.18% | 92.79% |
| | DoLa | 94.24% | 34.36% | 92.49% |
| | Proposed | 95.47% | 34.37% | 93.90% |

### XSum Results

| Model | Decoding Method | factKB | rougeL | bert-Precision |
|-------|----------------|--------|--------|----------------|
| **Huggyllama Llama-7B** | Default | 38.68% | 12.38% | 86.96% |
| | CAD | 58.27% | 12.86% | 89.16% |
| | DoLa | 52.95% | 13.09% | 88.08% |
| | Proposed | 65.31% | 13.46% | 90.42% |
| **Llama3.1 8B** | Default | 42.89% | 11.80% | 87.27% |
| | CAD | 63.60% | 12.90% | 90.22% |
| | DoLa | 72.35% | 13.56% | 91.64% |
| | Proposed | 74.17% | 13.87% | 92.22% |
| **Gemma 7B** | Default | 26.36% | 10.07% | 85.15% |
| | CAD | 51.23% | 12.02% | 88.24% |
| | DoLa | 43.53% | 9.79% | 82.69% |
| | Proposed | 53.27% | 12.81% | 89.61% |
| **Mistral 7B v0.1** | Default | 52.05% | 13.18% | 89.51% |
| | CAD | 70.18% | 14.56% | 92.66% |
| | DoLa | 69.92% | 13.65% | 91.86% |
| | Proposed | 74.42% | 14.26% | 93.57% |

## Files Structure

```
├── main.py              # Novel enhanced CAD implementation with DoLa-inspired layer selection
├── cad.py               # Context-Aware Decoding implementation
├── dola.py              # DoLa (Decoding by Contrasting Layers) implementation
├── eval/
│   └── evaluate_summary.py  # Evaluation script for summarization tasks
├── run_main.sh          # Script to run main.py
├── run_cad.sh           # Script to run cad.py
├── run_dola.sh          # Script to run dola.py
├── exp_cnndm.sh         # CNN/DailyMail experiment script
├── exp_xsum.sh          # XSum experiment script
└── outputs/             # Generated outputs directory
```

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Set up Hugging Face authentication (update the token in the Python files):
```python
from huggingface_hub import login
login(token="your_hf_token_here")
```

## Usage

### 1. Context-Aware Decoding (CAD) - `cad.py`

**Purpose**: Implements context-aware decoding 

**Key Features**:
- Context-aware weight assignment
- Top-p filtering and projection

**Arguments**:
- `--model_name_or_path`: Path to pretrained model or HuggingFace model identifier
- `--file_mode`: Input file mode (format: "fin|path/to/input.jsonl")
- `--max_seq_length`: Maximum sequence length
- `--decode_truncate_len`: Truncation length for decoding (default: 50)
- `--decode_depth`: Decoding depth (default: 2)
- `--projection_top_p`: Top-p value for projection (default: 0.2)
- `--filter_top_p`: Top-p filtering value (default: 1.0)
- `--filter_top_p_prior`: Prior top-p filtering value (default: 1.0)
- `--seed`: Random seed for reproducibility
- `--use_slow_tokenizer`: Use slow tokenizer (required for some models)
- `--big_model_inference`: Enable big model inference ("yes"/"no", default: "no")

**Example Usage**:
```bash
bash run_cad.sh 2023 "0,1" "fin|eval/cnndm_example_input/cnndm_1_0.jsonl" 2048 1948 100 0.9
```

### 2. DoLa (Decoding by Contrasting Layers) - `dola.py`

**Purpose**: Implements DoLa decoding method that contrasts different transformer layers.

**Key Features**:
- Layer contrast-based decoding
- Jensen-Shannon divergence for layer selection

**Arguments**:
- `--model_name_or_path`: Path to pretrained model or HuggingFace model identifier
- `--file_mode`: Input file mode (format: "fin|path/to/input.jsonl")
- `--max_seq_length`: Maximum sequence length
- `--decode_truncate_len`: Truncation length for decoding (default: 50)
- `--decode_depth`: Decoding depth (default: 2)
- `--projection_top_p`: Top-p value for projection (default: 0.2)
- `--filter_top_p`: Top-p filtering value (default: 1.0)
- `--seed`: Random seed for reproducibility
- `--use_slow_tokenizer`: Use slow tokenizer (required for some models)

**Example Usage**:
```bash
bash run_dola.sh 2023 "0" "fin|eval/cnndm_example_input/cnndm_1_0.jsonl" 2048 1948 100 0.9
```

### 3. Main Context-Aware Decoding - `main.py`

**Purpose**: Novel method combining CAD implementation with DoLa layer selection.

**Key Features**:
- DoLa layer selection integration
- Context-aware weight assignment

**Arguments**:
- `--model_name_or_path`: Path to pretrained model or HuggingFace model identifier
- `--file_mode`: Input file mode (format: "fin|path/to/input.jsonl")
- `--max_seq_length`: Maximum sequence length
- `--decode_truncate_len`: Truncation length for decoding (default: 50)
- `--decode_depth`: Decoding depth (default: 2)
- `--projection_top_p`: Top-p value for projection (default: 0.2)
- `--filter_top_p`: Top-p filtering value (default: 1.0)
- `--filter_top_p_prior`: Prior top-p filtering value (default: 1.0)
- `--seed`: Random seed for reproducibility
- `--use_slow_tokenizer`: Use slow tokenizer (required for some models)
- `--big_model_inference`: Enable big model inference ("yes"/"no", default: "no")

**Example Usage**:
```bash
bash run_main.sh 2023 "0,1" "fin|eval/cnndm_example_input/cnndm_1_0.jsonl" 2048 1948 100 0.9
```

### 4. Evaluation Script - `eval/evaluate_summary.py`

**Purpose**: Evaluates generated summaries using ROUGE, BERTScore, and factuality metrics.

**Arguments**:
- `--data_path`: Path to input data file
- `--pred_path`: Path to prediction output file

**Example Usage**:
```bash
python eval/evaluate_summary.py \
    --data_path ./eval/cnndm_example_input/cnndm_1_0.jsonl \
    --pred_path ./outputs/main/cnn_dm/gemma_7b/cnndm_1_0.jsonl.output_topp0.9_genlen100.jsonl
```

## Input Data Format

The input files should be in JSONL format with the following structure:

```json
{
    "input_index": 0,
    "assigned_model": "meta-llama/Llama-3.1-8B",
    "assigned_process": 0,
    "context_string": "Article: [article content] Summarize the article in three sentences. Summary:",
    "assigned_weight": 1,
    "gold_answers": "Reference summary text",
    "filter_p": 1,
    "article": "Full article content"
}
```

**Key Fields**:
- `input_index`: Unique identifier for the input
- `assigned_model`: Model to use for this process
- `assigned_process`: Process rank (0, 1, etc.)
- `context_string`: Input context for generation
- `assigned_weight`: Weight for context-aware decoding (1 for context, 0 for no context)
- `gold_answers`: Reference answer for evaluation
- `filter_p`: Top-p filtering parameter
- `article`: Full article content for evaluation

## Experiment Scripts

### CNN/DailyMail Experiments
```bash
bash exp_cnndm.sh
```

### XSum Experiments
```bash
bash exp_xsum.sh
```

## Output Format

The scripts generate JSONL output files with the following structure:

```json
{
    "tokens": [[generated_token_ids]],
    "string": ["generated_text"],
    "assigned_process": 0,
    "assigned_model": "model_name",
    "output_index": 0,
    "input_index": 0
}
```

## Supported Models

The codebase supports various language models including:
- LLaMA models (meta-llama/Llama-3.1-8B, etc.)
- Gemma models (google/gemma-7b)
- Mistral models (mistralai/Mistral-7B-v0.1)
- OPT models
- GPT-NeoX models
- T5 models (seq2seq)

## Configuration

### Environment Variables
- `CUDA_VISIBLE_DEVICES`: Specify GPU devices to use
- `HF_HOME`: HuggingFace cache directory

### Model-Specific Settings
- For LLaMA models: Uses `LlamaForCausalLM` and `LlamaConfig`
- For GPT-NeoX models: Uses `GPTNeoXTokenizerFast`
- For T5 models: Uses `AutoModelForSeq2SeqLM`

## Notes

1. **HuggingFace Token**: Update the `login(token="")` line in each Python file with your HuggingFace token.

2. **Cache Directory**: Modify the `hf_cache` variable in shell scripts to point to your desired cache directory.

3. **GPU Memory**: For large models, use `--big_model_inference yes` to enable model sharding across multiple GPUs.

4. **Batch Size**: Currently supports batch size of 1 due to variable context lengths.

5. **Model Compatibility**: Some models require specific tokenizer settings (e.g., `--use_slow_tokenizer` for certain models).

## Troubleshooting

- **CUDA Out of Memory**: Reduce `max_seq_length` or enable `big_model_inference`
- **Tokenizer Issues**: Ensure `--use_slow_tokenizer` is used for compatible models
- **Distributed Issues**: Check that the number of processes matches the `assigned_process` values in input data
- **Model Loading**: Verify HuggingFace token is set correctly for gated models
