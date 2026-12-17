---
title: "Fine-Grained Dress Retrieval with CLIP & Cross-Attention"
date: 2026-12-17
summary: "Two-stage text-to-image dress retrieval combining CLIP (ViT-B/32) coarse search with a Cross-Attention reranker."
weight: 6
tags: ["Multimodal AI", "CLIP", "PyTorch", "Information Retrieval"]
author: "Suyog Ghimire"
showToc: false
hidemeta: false
draft: false
---

## Overview

Standard CLIP compresses an entire image into a single 512-d vector, which often misses fine-grained fashion attributes like sleeve length, lace texture, or neckline cuts. This project implements a two-stage text-to-image retrieval pipeline on fashion dresses that pairs coarse CLIP search with a token-level Cross-Attention reranker.

### Key Highlights
*   **Two-Stage Architecture**: Stage 1 retrieves the Top-50 candidates using pre-encoded 512-d OpenAI CLIP (`ViT-B/32`) embeddings; Stage 2 reranks them using Multi-Head Cross-Attention between text tokens (`[77 × 512]`) and image patch tokens (`[50 × 512]`) trained with InfoNCE loss.
*   **Score Blending**: Combines the reranker score and coarse CLIP similarity (`α = 0.8`), preventing overfitting while retaining a coarse retrieval prior.
*   **Strong Gains on Fashion200k**: Evaluated on 1,197 test dress queries (12,000 train / 1,500 val / 1,197 test), improving Recall@1 from 11.70% to 20.22%, Recall@5 from 29.82% to 46.62%, and cutting median rank from 15 to 7.
*   **Reproducible Workflow**: Includes scripts for dataset download from Hugging Face, patch embedding precomputation, training, evaluation, and ablation notebooks.

### Technologies
*   **Core**: Python, PyTorch, OpenAI CLIP (`ViT-B/32`)
*   **Modeling**: Multi-Head Cross-Attention Reranker, InfoNCE Loss
*   **Data & Ecosystem**: Hugging Face `datasets`, NumPy, Pandas, Matplotlib
*   **Dataset**: Fashion200k (filtered to dresses)

[View Code on GitHub](https://github.com/Suyog-16/fine-grained-retrieval-clip)
