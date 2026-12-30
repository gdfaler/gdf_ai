# GDF AI

A small language model built with PyTorch. Train a tokenizer on your own text, train the transformer and try it in a browser or terminal. The default model has **3,344,640 parameters**, four layers and a 128-token context window.

[Model](backend/model.py) · [Configuration](backend/config.py) · [Training](backend/train.py) · [Generation](backend/generate_utils.py) · [Tests](tests)

**What to expect.** The model mostly memorizes the small [Russian-language dialogue dataset](backend/train.txt) included here. Try a question from the dataset, then rephrase it and compare the answers. The repository includes no pretrained weights. Once you install the dependencies, training and generation run locally.

## Quick start

### 1. Set up Python

These instructions use Python 3.12. Clone the repository and run the remaining commands from its root.

```sh
git clone https://github.com/gdfaler/gdf_ai.git
cd gdf_ai
```

| Platform | Create the environment | Activate it |
|---|---|---|
| Windows PowerShell | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| Linux / macOS | `python3.12 -m venv .venv` | `source .venv/bin/activate` |

Choose **one** installation option.

**NVIDIA on Windows or Linux.** The [requirements file](requirements.txt) pins the CUDA 12.8 build of PyTorch. The training script uses BF16 when CUDA is available.

```sh
python -m pip install -r requirements.txt
```

**CPU on Windows or Linux.** Install the CPU build of PyTorch separately from the other dependencies.

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.4.4 sentencepiece==0.2.1 flask==3.1.3
```

**macOS on Apple Silicon.** The scripts fall back to the CPU when CUDA is unavailable, including on Apple Silicon.

```sh
python -m pip install torch==2.11.0 numpy==2.4.4 sentencepiece==0.2.1 flask==3.1.3
```

### 2. Train the model

For the first run, keep the default dataset and settings. Run these commands in order.

```sh
python backend/train_tokenizer.py
python backend/preprocess.py
python backend/train.py
```

| Step | Files created in `backend/` |
|---|---|
| [Train the SentencePiece BPE tokenizer](backend/train_tokenizer.py) | `tokenizer.model` and `tokenizer.vocab` |
| [Encode the text](backend/preprocess.py) | `tokens.npy`, an array of token IDs |
| [Train the transformer](backend/train.py) | `checkpoint.pt`, `checkpoint_best.pt` and `train_log.csv` |

Every 50 steps, the script prints the mean training loss, throughput in tokens per second and current learning rate. Every 200 steps, it also measures validation loss, prints sample replies and saves a checkpoint.

### 3. Try the chat

For the [web interface](frontend/templates/index.html), start the server and open [127.0.0.1:5000](http://127.0.0.1:5000). Flask runs in debug mode for local experiments.

```sh
python backend/app.py
```

For the console interface, run the command below. Type `exit` to quit.

```sh
python backend/chat.py
```

Both interfaces load `tokenizer.model` and the latest weights from `checkpoint.pt`. If the tokenizer exists but the checkpoint is missing, the web server prints a warning and uses a randomly initialized model. The console client stops.

## Model architecture

[LLaMAMini](backend/model.py) shares the weight matrix between the input embeddings and the output projection. Each block uses RMSNorm, causal multi-head attention with rotary position embeddings (RoPE) and a SwiGLU feed-forward network.

During [generation](backend/generate_utils.py), the model processes up to the last 128 prompt tokens and stores their attention keys and values in a KV cache. While the window has room, each step processes one new token. Once the window fills, the model recomputes the last 128 tokens at every step.

| Settings in [config.py](backend/config.py) | Defaults |
|---|---|
| `VOCAB_SIZE` / `BLOCK_SIZE` | 512 vocabulary entries and a 128-token context window |
| `LAYERS` / `HEADS` / `DIM` | 4 blocks, 4 attention heads and a hidden dimension of 256 |
| `BATCH_SIZE` / `TOKENS_PER_STEP` | 32 windows per batch and 4,096 tokens per optimizer step |
| `MAX_STEPS` / `WARMUP_STEPS` | 2,000 steps including 100 warmup steps |
| `LR` / `MIN_LR` | Cosine decay from 0.0003 to 0.00003 after warmup |
| `WEIGHT_DECAY` / `GRAD_CLIP` | AdamW with 0.1 weight decay on weight matrices and gradient norm clipping at 1.0 |
| `VAL_FRACTION` / `EVAL_INTERVAL` | The last 2% of tokens, with a minimum of 516 at the default window size. Evaluation runs every 200 steps. |

## Experiments

### Train on your own text

Edit [backend/train.txt](backend/train.txt) or point `TRAIN_TXT_PATH` to another file. For dialogue data, keep the exact speaker labels and line breaks used by [`build_prompt`](backend/generate_utils.py). The supplied dataset uses a Russian user label followed by the assistant label `GDF AI`.

If you change the tokenizer, run all three training commands again without `--resume`. Two tokenizers with the same vocabulary size can assign different meanings to the same token IDs. To keep an earlier model, back up its weights and matching tokenizer together before you start.

### Resume training

Pressing `Ctrl+C` during the training loop saves the weights, current step and optimizer state in `checkpoint.pt`. Resume with

```sh
python backend/train.py --resume
```

The `checkpoint_best.pt` file holds the weights and configuration from the evaluation with the lowest validation loss. It omits the optimizer state. If `val_loss` rises while `train_loss` falls in `train_log.csv`, the model may be overfitting.

### Work with larger datasets

Keep large corpora in `data/`, which Git ignores. The [dataset loader](backend/dataset.py) reads windows from a memory-mapped `tokens.npy` file. During preprocessing, `preprocess.py` still reads the entire source text into memory.

If you run out of GPU memory, lower `BATCH_SIZE`. To maintain the target number of tokens per optimizer step, choose a batch size such that `TOKENS_PER_STEP` is evenly divisible by `BATCH_SIZE × BLOCK_SIZE`.

<details>
<summary>RTX 5070 Ti benchmarks</summary>

Training on the original small corpus took about 40 seconds. The separate measurements below used synthetic data, a context window of 1,024 tokens and a vocabulary of 32,000. The time estimates use the measured throughput and a budget of 20 tokens per parameter.

| Model | Tokens/s | GPU memory | Estimated time |
|---|---:|---:|---:|
| 55M (512 × 12) | ~88,000 | 6 GB | ~3.5 hours |
| 110M (768 × 12) | ~52,000 | 8 GB | ~12 hours |
| ~336M (1,024 × 24) | ~19,000 | 11 GB | ~4 days |

</details>

## HTTP API

Start the [Flask server](backend/app.py) and send a request from another terminal. These examples check the HTTP interface. To see a familiar reply from the default model, replace `Hello!` with a question from the [training data](backend/train.txt).

**macOS and Linux**

```sh
curl -X POST http://127.0.0.1:5000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Hello!", "max_tokens":40, "temperature":0.0}'
```

**Windows PowerShell**

```powershell
$body = @{ message = 'Hello!'; max_tokens = 40; temperature = 0.0 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/chat -ContentType 'application/json; charset=utf-8' -Body $body
```

`POST /chat` accepts a JSON object. The `message` field contains one user turn. The server keeps no conversation history. The optional `max_tokens` and `temperature` fields default to 120 and 0 respectively. The server clamps the number of new tokens to the range 1–512. At zero temperature, generation selects the most likely token.

The reply is a string in the `response` field. An empty or whitespace-only message returns the following JSON.

```json
{"response": ""}
```

## Tests

```sh
python -m unittest discover -s tests -v
```

The [model tests](tests/test_model.py) compare cached generation with a full forward pass and check context limits and checkpoint loading. The [dataset tests](tests/test_dataset.py) check the training and validation split and the one-token shift between inputs and targets. The tests run without a trained model.

## License

MIT
