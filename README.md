# MiniGPT

A lightweight GPT-style language model built from scratch using **PyTorch**. This project implements the core components of the Transformer architecture and generates text using autoregressive decoding.

## Features

- Character-level tokenizer
- Token & Positional Embeddings
- Masked Multi-Head Self-Attention
- Transformer Blocks
- Feed Forward Network
- Layer Normalization
- Residual Connections
- Temperature-based Text Generation

## Project Structure

```
MiniGPT/
│── gpt.py
│── input.txt
│── gpt_model.pth
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/MiniGPT.git
cd MiniGPT
pip install torch
```

## Usage

Train the model and start interactive text generation:

```bash
python gpt.py
```

After training, the model is saved as `gpt_model.pth`.

Type `exit` to quit the chatbot.

## Hyperparameters

- Embedding Dimension: 128
- Transformer Layers: 2
- Attention Heads: 4
- Block Size: 128
- Batch Size: 32
- Optimizer: AdamW
- Learning Rate: 1e-3

## Future Improvements

- Top-K / Top-P Sampling
- Dropout
- GPU Support
- Byte Pair Encoding (BPE)
- KV Cache

## Technologies

- Python
- PyTorch
