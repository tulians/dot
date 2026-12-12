# dot ML Library

**dot** is a hardware-aware machine learning library written in C, optimized for the **EDU-CIAA-NXP** board (NXP LPC4337, ARM Cortex-M4F).

It provides fast matrix operations and neural network inference with a minimal memory footprint and **zero dynamic memory allocation**.

## 🚀 Key Features

- **CMSIS-DSP Acceleration:** On the target, matrix multiplication is delegated to Arm's hand-optimized CMSIS-DSP kernels (`arm_mat_mult_f32`, `arm_mat_mult_q15`), which use the Cortex-M4F FPU and SIMD instructions.
- **Float32 and Q15 Fixed-Point:** Both `Matrix` (float) and `MatrixQ15` (int16 Q15) types are supported, along with matching dense layers.
- **Hardware-Aware Memory Banking:** Data is spread across the LPC4337 SRAM banks (RAM1, RAM2, RAM3) so operands and results don't compete for the same bus.
- **Zero-Allocation Inference:** Matrices are statically allocated, and sequential models reuse two alternating ("ping-pong") workspace buffers, so execution is deterministic.
- **Host-Testable:** When not compiling for ARM, the library falls back to portable C loops, so it can be unit-tested on Linux.
- **Cycle-Accurate Benchmarking:** `benchmark.h` measures clock cycles using the Cortex-M DWT cycle counter.

## 🛠 Technical Decisions

### 1. Memory Architecture (SRAM Banking)
The LPC4337 has several SRAM banks on separate AHB bus-matrix ports. `matrix.h` provides placement macros:
- `SRAM_BANK_A` → RAM2
- `SRAM_BANK_B` → RAM3
- `SRAM_BANK_C` → RAM1

The macros place buffers in zero-initialized `.bss` sections, so large matrices take no flash space and need no copy at boot.

Combined with `DEFINE_MATRIX(name, rows, cols, bank)` (or `DEFINE_MATRIX_Q15`), this lets you place inputs and results in different banks so the CPU can read operands and write results in parallel.

### 2. Target / Host Split
- **ARM target (`__arm__`):** Uses CMSIS-DSP (`libarm_cortexM4lf_math`).
- **Host:** Uses a simple triple-loop implementation, so logic can be built and tested with plain `gcc`.

### 3. Neural Network Layers
`nn.h` provides:
- `DenseLayer` / `DenseLayerQ15` with `dense_layer_forward` / `dense_layer_forward_q15`
- `SequentialModel` with `sequential_forward` (one buffer per layer)
- `sequential_forward_with_workspace`, which alternates between two caller-provided workspace buffers so RAM use stays constant
- Activations: ReLU (`activation_relu`, `activation_relu_q15`)

## 📂 Project Structure

```
projects/dot/
├── inc/            Public headers (matrix.h, nn.h, benchmark.h, tests.h)
├── src/
│   ├── matrix.c    Matrix engine (CMSIS-DSP on target, portable C on host)
│   ├── nn.c        Dense layers, activations, sequential models
│   ├── benchmark.c DWT cycle counter helpers
│   ├── tests.c     On-target self-tests (run at boot by main.c)
│   └── main.c      Example: self-tests + 50x50 matrix multiplication benchmark
└── config.mk       Build options (FPU, LPCOpen, sAPI, ...)
libs/               Third-party: CMSIS core & DSP, LPCOpen, sAPI, Unity
tests/              Host unit tests (Unity) for the matrix and nn code
scripts/            Build system support (board, openocd, program selection)
```

## 🔨 How to Build

Requirements: `arm-none-eabi-gcc`, `make`, `openocd` (for flashing), and optionally `clang-format`.

From the repository root:

```bash
make            # Build firmware for the EDU-CIAA-NXP
make download   # Flash the board via OpenOCD
make test       # Build and run host unit tests (Unity, gcc)
make format     # Apply clang-format to project sources
make clean      # Remove build output
```

CI (GitHub Actions) checks formatting, runs the host tests, and builds the firmware on every push and pull request to `master`.

## 🚥 Example Application

`main.c` first runs the on-target self-tests (`run_unit_tests`), then fills two 50x50 matrices with pseudo-random values, multiplies them, and reports over the USB UART (115200 baud):

- Self-test result, total clock cycles for the multiplication, and a sample result value.
- **Solid Red LED (LED2):** A self-test failed (execution halts).
- **Blinking Green LED (LED3):** All steps completed successfully.
