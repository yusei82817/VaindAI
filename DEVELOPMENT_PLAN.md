# VaindAI Development Plan

## Project direction

VaindAI is a from-scratch language-model research project. The initial goal is to implement and train a small decoder-only Transformer without importing pretrained model weights.

## Development principles

- Keep all source code and configuration in this Git repository.
- Start with a CPU-compatible minimal model and verify correctness before scaling up.
- Keep datasets and model checkpoints out of Git when they become large; track their provenance and instructions instead.
- Record experiments, random seeds, model configuration, and evaluation results.
- Do not commit secrets, private data, or datasets without confirming their licenses.

## Milestones

1. Inspect the Chromebook Linux environment and verify Python, Git, available RAM, and accelerator support.
2. Create a reproducible Python environment.
3. Implement a tokenizer and a tiny training corpus pipeline.
4. Implement a decoder-only Transformer and unit tests.
5. Train a tiny next-token prediction model on a small, permitted dataset.
6. Add text generation and basic evaluation.
7. Define VaindAI's specific application and adapt the data and training objective accordingly.

## Initial constraints

The target machine is a Chromebook with Debian Linux. GPU availability is unknown. Initial development must therefore work on CPU and use small configurations. Large-scale pretraining is out of scope until compute resources are confirmed.
