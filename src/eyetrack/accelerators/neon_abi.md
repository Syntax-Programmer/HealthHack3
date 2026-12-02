# ARMv8 NEON C Kernel ABI Specification (Arduino UNO Q / QRB2210)

The `VisionKernelBackend` in `eyetrack.accelerators.backend` supports loading a compiled C/C++ shared object (`libeyetrack_neon.so`) for hot inner loops on the Qualcomm Dragonwing QRB2210 (quad-core ARM Cortex-A53 with ARMv8 NEON).

## Exported C Symbol

```c
#include <stdint.h>

/**
 * Compute Timm & Barth radial-gradient eye-center objective map.
 *
 * Buffers are row-major contiguous of shape (height x width):
 *   - grad_x, grad_y, grad_mag: float32[height * width]
 *   - candidate_mask: uint8_t[height * width] (non-zero inside eyelid mask)
 *   - out_scores: float32[height * width] (caller-allocated, zero-initialized)
 *
 * Returns 0 on success, non-zero on invalid dimensions.
 */
int eyetrack_timm_barth_f32(
    const float *grad_x,
    const float *grad_y,
    const float *grad_mag,
    const uint8_t *candidate_mask,
    int width,
    int height,
    float min_grad_ratio,
    float *out_scores
);
```

## Notes for ARMv8 NEON Implementation

1. Keep `width <= 64` for eye ROIs so `grad_x/y`, `dx/dy`, and normalized vectors stay resident in L1 cache (32 KiB on Cortex-A53).
2. Vectorize inner loop across 4 gradient pixels at a time using `float32x4_t` (`vfmaq_f32`, `vrsqrteq_f32` + one Newton-Raphson step for fast `1/sqrt(dx^2 + dy^2)`, and `vmaxq_f32(dot, vdupq_n_f32(0.0f))`).
3. Build on target Debian ARM64 with:
   ```bash
   aarch64-linux-gnu-gcc -O3 -march=armv8-a+simd -shared -fPIC eyetrack_neon.c -o libeyetrack_neon.so -lm
   ```
