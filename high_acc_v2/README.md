# Group 15 Dense Granite 1B pure Q4_K

The Ultra96-V2 completed all 50 public items at **80.7/100** and **2.47 decode tok/s** with zero benchmark errors and FPGA offload failures. Two Wario runs scored **78.4/100**. The board used four inference and batch threads, a 299999 kHz CPU clock, and 249.9975 MHz fabric. The median steady-state decode rate across the ten multi-token items was 2.418 tok/s. [Board result](reports/board-dense/public.json) · [Wario result](reports/granite-dense-q4-1.json)

The submission uses the `gemv_q4k_sg_pair` scatter-gather bitstream with page-table prefetch. The driver defaults to the tested staging budgets of 832 MiB contiguous and 128 MiB page-backed memory, so the grader can load it without module arguments. The module was rebuilt for `5.15.19-xilinx-v2022.1` with that default. The measured run used the same driver logic and supplied 128 MiB explicitly.

## Model URL

The public Hugging Face repository hosts the exact `granite-dense-q4.gguf` at a pinned commit. The file is 921,999,104 bytes with SHA-256 `e42870abf6b32d9c8ce1f46e5e47f9019787f069e4bf6077b21383ccfb67b259`. Run this from the repository root to recheck the download and manifest.

```sh
python3 verify_submission.py --model-url 'https://huggingface.co/zKermit/granite-h-1b-pure-q4k/resolve/36853d975b3154aa85aab5bf02c9d5a28ce7da4f/granite-dense-q4.gguf'
```

The manifest retains the `kernel` section used in successful Classroom runs. The older LRC schema describes the bitstream and model fields only.

## Build and submit

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CPU_ARM_ARCH=armv8-a \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --target llama-server llama-cli --parallel 2
```

The measured server used `-t 4 -tb 4 -c 1024 -np 1 -b 128 -ub 32 --load-mode mmap --cache-ram 0 --ctx-checkpoints 0 --no-warmup`. The grader's CLI flags take precedence over the package's board defaults.

The Vivado and Vitis sources are in `source/hls/`. The kernel module source is in `source/runtime/driver/`. Extract the whole ZIP into the Classroom clone root alongside its existing workflows. Keep `vendor/`, `source/`, and the root hardware files when committing. Push to `main` after the hosted model passes verification.
