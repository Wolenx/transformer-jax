# Transformer from Scratch (JAX, Manual VJPs)

A minimal, from-scratch implementation of a modern decoder-only Transformer in JAX with **hand-derived analytical backward passes (VJPs)** verified to `float64` machine precision (`~1e-16` relative error) against `jax.vjp`.

## Architecture
- **Pre-RMSNorm** residual blocks
- **Grouped-Query Attention (GQA)**
- **QK-Norm** & **RoPE** (Rotary Position Embeddings)
- **Attention logit soft-capping** (`c * tanh(S / c)`)
- **SwiGLU** MLP
- **Parallel next-token readout** (`Y @ W_out`) with causal masking

## Repository Structure
- `src/ops.py` — Core forward ops and analytical VJPs
- `src/model.py` — `Transformer_QGA_SwiGLU` pytree and `lax.scan` forward/backward loops
- `src/optim.py` — Manual Adam update
- `tests/verify_vjp.py` — `float64` gradient verification against `jax.vjp`
- `math/` — Analytical VJP derivations and notes

## Quickstart
```bash
# Verify manual gradients against jax.vjp (float64)
python -m tests.verify_vjp

# Run parallel next-token copy task + autoregressive rollout
python -m experiments.parallel_copy