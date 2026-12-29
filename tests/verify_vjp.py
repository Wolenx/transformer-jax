"""Verify manual forward and analytical VJP backward passes against jax.vjp in float64."""

import jax
import jax.numpy as jnp
import jax.random as jrd

jax.config.update("jax_enable_x64", True)

from src.model import Transformer_QGA_SwiGLU


def verify_vjp(
    depth=2,
    trans_hidden_dim=8,
    input_dim=16,
    out_dim=9,
    mlp_hidden_dim=32,
    hq=4,
    hkv=2,
    seq_len=8,
    rel_tol=1e-12,
    seed=0,
):
    k_model, k_x, k_grad = jrd.split(jrd.PRNGKey(seed), 3)

    model = Transformer_QGA_SwiGLU(
        depth=depth,
        trans_hidden_dim=trans_hidden_dim,
        input_dim=input_dim,
        out_dim=out_dim,
        MLP_hidden_dim=mlp_hidden_dim,
        Hq=hq,
        Hkv=hkv,
        key=k_model,
    )

    X = jrd.normal(k_x, (seq_len, input_dim))
    err_grad = jrd.normal(k_grad, (seq_len, out_dim))

    # Manual forward + analytical backward pass
    out_m, Y_final, history = model.forward_training(X)
    hout_m, (hTrans_m, hSwiGLU_m, hQK_m, hRMS_m) = model.backwardgrad(
        err_grad, Y_final, history
    )

    # Reference JAX autodiff VJP
    out_r, vjp_fn = jax.vjp(lambda m, x: m(x), model, X)
    hmodel_r, _ = vjp_fn(err_grad)

    checks = [
        ("forward", out_m, out_r),
        ("Trans", hTrans_m, hmodel_r.Trans_params),
        ("SwiGLU", hSwiGLU_m, hmodel_r.SwiGLU_params),
        ("QK_norm", hQK_m, hmodel_r.qk_norml_params),
        ("RMS_norm", hRMS_m, hmodel_r.rmsnorm_params),
        ("out_matrix", hout_m, hmodel_r.out_matrix),
    ]

    print("=== Parallel VJP Verification (float64) ===")
    all_passed = True
    for name, manual, ref in checks:
        abs_err = float(jnp.max(jnp.abs(manual - ref)))
        scale = float(jnp.max(jnp.abs(ref)))
        rel_err = abs_err / max(scale, 1e-30)
        passed = rel_err < rel_tol
        all_passed = all_passed and passed
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name:12s} | abs = {abs_err:.3e} | rel = {rel_err:.3e}")

    if not all_passed:
        raise AssertionError(f"One or more VJP checks exceeded rel_tol={rel_tol:.1e}")

    print("\nAll checks passed.")


if __name__ == "__main__":
    verify_vjp()