"""GPU / CUDA helpers.

TensorFlow will automatically use CUDA-enabled GPUs if your environment is configured properly.
This module provides a small helper to:
- print detected GPUs
- enable memory growth (prevents TF from grabbing all GPU memory at once)
- optionally enable mixed precision
"""

from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf


@dataclass
class GPUInfo:
    has_gpu: bool
    gpus: list[str]


def setup_gpu(memory_growth: bool = True, mixed_precision: bool = False) -> GPUInfo:
    """Configure TensorFlow GPU settings (safe to call multiple times)."""
    gpus = tf.config.list_physical_devices("GPU")
    gpu_names: list[str] = []

    if not gpus:
        print("[GPU] No GPU detected by TensorFlow. Training will run on CPU.")
        return GPUInfo(has_gpu=False, gpus=[])

    for gpu in gpus:
        try:
            details = tf.config.experimental.get_device_details(gpu)
            name = details.get("device_name") or str(gpu)
        except Exception:
            name = str(gpu)
        gpu_names.append(name)

    print(f"[GPU] Detected {len(gpus)} GPU(s): {gpu_names}")

    if memory_growth:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception as e:
                print(f"[GPU] Could not set memory growth for {gpu}: {e}")

    if mixed_precision:
        try:
            from tensorflow.keras import mixed_precision as mp

            mp.set_global_policy("mixed_float16")
            print("[GPU] Mixed precision enabled (policy=mixed_float16).")

            # NOTE: When using mixed precision, you may want to set the final Dense dtype to float32.
        except Exception as e:
            print(f"[GPU] Failed to enable mixed precision: {e}")

    return GPUInfo(has_gpu=True, gpus=gpu_names)
