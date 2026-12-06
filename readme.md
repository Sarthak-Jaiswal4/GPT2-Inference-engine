# GPT-2 Inference Engine (C++)

A from-scratch, CPU-based GPT-2 inference engine written in C++. The project implements the main stages required to turn input text into a next-token prediction:

1. GPT-2 byte-level tokenization and BPE.
2. Token and positional embedding lookup.
3. Transformer forward pass with causal multi-head self-attention.
4. Layer normalization, GELU feed-forward layers, and residual connections.
5. Final vocabulary projection and greedy next-token selection.

> **Project status:** This README describes the implementation shared so far. It is a basic reference inference implementation, not a production-optimized runtime. Verify the current source tree and build command for your checkout before running it.

## Features

- **GPT-2 tokenizer**
  - Loads vocabulary and merge rules from `tokenizer.json`.
  - Builds the reversible GPT-2 byte-to-Unicode mapping.
  - Pre-tokenizes text and applies ranked Byte Pair Encoding (BPE).
  - Converts final token strings to vocabulary IDs.
- **Embeddings**
  - Looks up token embeddings.
  - Adds learned absolute positional embeddings.
- **Transformer**
  - Implements pre-LayerNorm Transformer blocks.
  - Computes query, key, and value projections.
  - Applies scaled dot-product attention and a causal mask.
  - Combines multiple attention heads and applies the output projection.
  - Implements the MLP with GELU and residual connections.
- **Output**
  - Applies the final LayerNorm.
  - Projects the final sequence position into vocabulary logits using the token embedding matrix.
  - Selects the highest-scoring token using greedy decoding.

## Model configuration

The implementation is written around GPT-2-style tensor shapes. For GPT-2 Small, the expected configuration is:

| Parameter | Value |
|---|---:|
| Vocabulary size | 50,257 |
| Hidden / embedding dimension | 768 |
| Transformer blocks | 12 |
| Attention heads | 12 |
| Head dimension | 64 |
| MLP intermediate dimension | 3,072 |
| Maximum context length | 1,024 |

The implementation's compile-time constants and loaded weights must agree with the selected checkpoint. These values should not be assumed to apply to every GPT-2 variant.

## How inference works

At a high level, the engine follows this pipeline:

```text
Input text
   |
   v
Pre-tokenization
   |
   v
Byte-level encoding
   |
   v
BPE merges
   |
   v
Token IDs
   |
   v
Token embeddings + positional embeddings
   |
   v
Transformer blocks
   |-- LayerNorm
   |-- Causal multi-head self-attention
   |-- Residual connection
   |-- LayerNorm
   |-- GELU MLP
   `-- Residual connection
   |
   v
Final LayerNorm
   |
   v
Vocabulary logits
   |
   v
Greedy next-token selection
```

### Tokenization

The tokenizer first splits the input into pre-token pieces. Each piece is converted from UTF-8 bytes into GPT-2's byte-level Unicode representation. It then repeatedly merges the adjacent pair with the best (lowest) learned merge rank until no eligible pair remains. The final symbols are looked up in the vocabulary to produce token IDs.

### Embeddings

For token position `t`, the initial representation is:

```text
input[t] = token_embedding[token_id[t]] + position_embedding[t]
```

The token embedding represents token identity; the positional embedding represents its absolute sequence position.

### Transformer block

Each block uses GPT-2's pre-LayerNorm structure:

```text
x1 = x + Attention(LayerNorm(x))
out = x1 + MLP(LayerNorm(x1))
```

Attention uses scaled dot products, a causal mask, row-wise softmax, and a weighted sum of value vectors. The MLP expands the hidden dimension, applies GELU, and projects back to the model dimension.

### Next-token prediction

After all Transformer blocks, the engine selects the final sequence position, applies the final LayerNorm, and computes one logit per vocabulary token. The current implementation uses greedy selection (`argmax`) to return the next token ID.

## Requirements

- A C++20-capable compiler (the implementation uses `std::span`).
- The [nlohmann/json](https://github.com/nlohmann/json) single-header or installed library.
- GPT-2-compatible model weights and tokenizer files.
- A build environment with the required source files and headers.

The code shown so far uses `std::span`, so compile in C++20 mode or newer.

## Model and tokenizer files

The tokenizer loader currently opens:

```text
../weights/tokenizer/tokenizer.json
```

This path is relative to the program's **working directory**, not necessarily the source file's directory. Run the executable from a directory where that relative path resolves, or update the path in the source.

The model loader must provide weights with the expected names, dimensions, and layout. In particular, check:

- Token embeddings and positional embeddings.
- Per-layer LayerNorm scale and bias.
- Q, K, V projection weights and biases.
- Attention output projection weights and bias.
- MLP first and second layer weights and biases.
- Final LayerNorm scale and bias.

The implementation assumes the projection matrices are laid out in the orientation used by its indexing expressions. Confirm the checkpoint conversion/loading code matches these assumptions.

## Build and run

The exact build command depends on the repository's source-file layout, how `nlohmann/json` is installed, and the model-loading code. A typical direct compilation command for a single-file project might look like:

```bash
g++ -std=c++20 -O2 main.cpp -o gpt2
```

For a multi-file project, list all required `.cpp` files or use the repository's build system. If `nlohmann/json` is not installed in a standard include path, add its include directory to the compiler command.

Run the executable from the expected working directory so the tokenizer and weight paths resolve:

```bash
./gpt2
```

Replace the example commands with the actual source files, build target, and CLI arguments used by your checkout.

## Current limitations and implementation notes

- **CPU reference implementation:** Matrix multiplication and attention are implemented with ordinary C++ loops. No CUDA, BLAS, SIMD, or other optimized kernel backend is included in the code described here.
- **No KV cache yet:** Generating subsequent tokens by repeatedly running the full sequence recomputes prior key/value projections. A KV cache is a major next optimization.
- **Greedy decoding:** The current `GPT()` function selects the highest-logit token. Temperature, top-k, top-p, and sampling are not implemented in that function.
- **Pre-tokenizer compatibility:** The shown `std::regex` pre-tokenizer uses ASCII letter and digit classes. The original GPT-2 tokenizer uses Unicode-aware character categories, and its numeric pattern limits a match to one through three digits. The shown ASCII regex is therefore not fully compatible for all Unicode text or numeric sequences.
- **GELU compatibility:** Ensure the `gelu()` implementation matches GPT-2's expected GELU variant (commonly the tanh-based `gelu_new` used by GPT-2 implementations).
- **Input validation:** Validate token IDs, sequence length, tensor dimensions, and loaded weight sizes before indexing model buffers.
- **Numerical validation:** Compare tokenization IDs and model logits against a trusted GPT-2 implementation to catch tokenizer, weight-layout, and floating-point discrepancies.

## Correctness checks

Before relying on generated output, test the engine in stages:

1. **Tokenizer parity:** Compare pre-token pieces and token IDs against the official GPT-2 tokenizer for ordinary English, leading spaces, contractions, punctuation, long digit sequences, and non-ASCII text.
2. **Embedding parity:** For a short token sequence, compare token-plus-position embeddings against a trusted implementation using the same checkpoint.
3. **Layer parity:** Compare intermediate LayerNorm, Q/K/V, attention, MLP, and block outputs.
4. **Logit parity:** Compare final logits for the same input prompt.
5. **Generation parity:** Compare greedy next-token IDs. Small floating-point differences can change the selected token when two logits are very close.

Useful test prompts include:

```text
Hello world
The quick brown fox jumps over the lazy dog.
I'm building a GPT-2 inference engine.
1234567
A sentence with punctuation: (one, two, three)!
```

## Repository layout

The exact layout depends on the checkout. The tokenizer code expects a tokenizer file at the relative path shown above. A possible organization is:

```text
project/
├── src/
│   ├── main.cpp
│   ├── tokenizer.cpp
│   ├── model.cpp
│   └── transformer.cpp
├── include/
│   └── ...
├── weights/
│   └── tokenizer/
│       └── tokenizer.json
└── README.md
```

Adjust this example to match the actual repository. Keep model weight files out of version control if they are large or subject to separate distribution terms.

## Roadmap

Potential next steps:

- Implement a KV cache for autoregressive decoding.
- Add exact Unicode-aware GPT-2 pre-tokenization and tokenizer parity tests.
- Add top-k, top-p, and temperature-based sampling.
- Add optimized CPU kernels (SIMD/BLAS).
- Add an optional CUDA backend.
- Add automated tests for tensor operations and intermediate model outputs.
- Add configurable model paths, prompt input, and generation length.

## Acknowledgements

- [OpenAI GPT-2](https://github.com/openai/gpt-2) for the model architecture and tokenizer design.
- [Hugging Face Transformers](https://github.com/huggingface/transformers) for widely used GPT-2 model and tokenizer reference implementations.
- [nlohmann/json](https://github.com/nlohmann/json) for JSON parsing in C++.

---

**Note:** This README is based on the implementation details provided in the conversation. Update the build instructions, repository tree, model download instructions, and command-line examples to reflect the actual project before publishing.
