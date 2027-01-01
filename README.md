# KytyPS5

[![Build KytyPS5 (Windows)](https://img.shields.io/github/check-runs/KytyPS5/KytyPS5/main?nameFilter=Build%20KytyPS5%20%28Windows%29&label=Build%20KytyPS5%20%28Windows%29)](https://github.com/KytyPS5/KytyPS5/actions/workflows/build.yml)
[![Build KytyPS5 (Linux)](https://img.shields.io/github/check-runs/KytyPS5/KytyPS5/main?nameFilter=Build%20KytyPS5%20%28Linux%29&label=Build%20KytyPS5%20%28Linux%29)](https://github.com/KytyPS5/KytyPS5/actions/workflows/build.yml)
[![Build KytyPS5 (macOS)](https://img.shields.io/github/check-runs/KytyPS5/KytyPS5/main?nameFilter=Build%20KytyPS5%20%28macOS%29&label=Build%20KytyPS5%20%28macOS%29)](https://github.com/KytyPS5/KytyPS5/actions/workflows/build.yml)
[![Platform](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Linux%20x64%20%7C%20macOS%20x86__64-0078D4.svg)](#system-requirements)
[![Status](https://img.shields.io/badge/status-active%20development-orange.svg)](#current-status)
[![License](https://img.shields.io/badge/license-GPL--2.0-blue.svg)](LICENSE)

**[Weekly updates](https://github.com/KytyPS5/KytyPS5/discussions/862)** — game progress, recent fixes, and ongoing development.

**[Development on Discord](https://discord.gg/UNrkMqGaBg)** — KytyPS5 development.

KytyPS5 is a free and open-source PlayStation 5 translation layer written in C++ for Windows
and Linux, with experimental macOS support. It is based on a heavily modified version of
[Kyty](https://github.com/InoriRus/Kyty). The project is in active development, and behavior
can change significantly between builds.

> [!IMPORTANT]
> KytyPS5 is not affiliated with Sony Interactive Entertainment or PlayStation. The project does
> not distribute games or copyrighted system software. Use only game files that you have obtained
> legally.

## Fork Optimizations & Benchmark Results

This fork (`bababuy1992-cmyk/KytyPS5`) focuses on lowering shader codegen and Vulkan hardware
overhead on top of upstream commit `d3e32515`, bringing PS5 compute and buffer access closer to
native PC GPU pipelines.

### Key Changes

- **Wave64 → native Wave32 lowering** for wave-size-independent compute shaders on Wave32 hosts,
  plus uniform op sharing across virtual Wave64 halves (`e3726f20`).
- **BDA `vec4` burst coalescing** (`EmitScalarBdaBurst`) with a **compact `OpLoopMerge` slow-path**
  for rare 16 KiB page-boundary crossings and exact `max_bda_burst` scratch sizing (`e3726f20`,
  `5383a9cc`).
- **Bit-exact `GLSLstd450NMin` / `NMax`** when one operand is a finite non-zero `F32` constant,
  avoiding the 11-instruction software emulation path even without `--relaxed-shader-float`
  (`5383a9cc`).
- **Read-only SSBO annotations** (`DecorationNonWritable`) on internal read-only buffers and
  non-coherent buffer arrays with no writes or atomics (`e3726f20`, `5383a9cc`).
- **Exact compute hazard tracking** using a 64-slot inline array with a 64-bit Bloom filter,
  narrow `eShaderWrite → eShaderRead | eShaderWrite` barriers (plus `eIndirectCommandRead` for
  indirect dispatches), read-only BDA separation, and per-buffer tracking for the shared-memory
  utility buffer (`e3726f20`, `5383a9cc`).
- **Lock-free fast-path** in `CommandScheduler::PopPendingOperations()` (`5383a9cc`).
- **Leaner `SPIRV-Tools-opt` pipeline** that runs `EliminateDeadFunctions` / `InlineExhaustive`
  only when `OpFunctionCall` is present, restricts `LocalSingleBlockLoadStoreElim` /
  `RedundancyElimination` to small shaders (`<=2048` words) or shaders with calls, and skips the
  optimizer on giant straight-line shaders (`>4096` words) to avoid ~8–15 ms compile hitches
  (`5383a9cc`, `699e8982`).
- **Per-command-buffer `VkDescriptorSet` cache & bind deduplication** (pool-epoch-tracked, 64-slot)
  for GPUs without `VK_KHR_push_descriptor`, plus **trimmed `vkCmdPushConstants`** byte ranges
  (Wave 4).
- **Tighter `BufferCache::DownloadBufferMemory` barriers & window** (`DownloadWindowSize` `512 KiB
  → 64 KiB`, exact `min..max` buffer barrier range, `eHost`-only `dstStageMask` for `eHostRead`)
  (Wave 4).
- **Zero-overhead software mesh fallback (`mesh → compute + vkCmdDrawIndirect` + pass-through VS)**
  for GPUs lacking `VK_EXT_mesh_shader` (Intel Iris Xe, GTX 10/16, Vega/RDNA1), with ring-buffered
  device-local BDA arena, `Aligned 16` `vec4` transfers, workgroup-compacted alive primitives,
  and raw-pass `CommandBuffer` bound-state invalidation (`ed235911`–`72bc4ade`; zero overhead on
  native mesh GPUs or non-mesh draws).
- **Hardware FP32 `ExecutionModeDenormFlushToZero` + exact divergent-barrier Wave32 lowering +
  2-inst `FPMedTri32` + uniform FP/RO-load sharing** (`9dfe69e9`–latest): uses hardware
  `DenormFlushToZero` when supported alongside `SignedZeroInfNanPreserve`, eliminates uniform FP
  duplication across Wave64 halves, and trims integrated-GPU initial utility pools (`−512 MiB`).
- **Persistent shader cache enabled by default** (`shader_cache_enabled = true`, `e3726f20`).
- **GCC 16 Linux build fixes** (explicit `vk::` types, `Ngs2RackOptionUnion` constructor,
  `WIN32`-only static `libstdc++`/`libgcc`, `e3726f20`).

- **Contiguous `ReadConstBuffer` burst coalescing & compact `OpLoopMerge` slow-path**
  (`EmitReadConstBufferBurst`, Wave 7): coalesces consecutive `s_buffer_load_dwordx2..x16` loads
  into 1 `PrepareMemoryResourceAccess` + 1 bounds branch (verified `S_BUFFER_LOAD_DWORDX16`:
  branches `18 → 4`, `words=1143`, GPU result `PASS`).
- **IR `Select` & `BitCast` round-trip folding** (`ConstantPropagation.cpp`, Wave 7): collapses
  `Select(LogicalNot(c), a, b)`, nested same-predicate chains (`Select(c, a, Select(c, b, d))`),
  and single-use `BitCast` ping-pong across `SelectU32`/`SelectF32`.

### Benchmark Results

- **Test hardware:** Intel Core i5-1235U, **Intel(R) Iris(R) Xe Graphics (ADL GT2)**
  (`subgroup=32`, `wave64=0`, `push_desc=0`, `push_const=256B`, `robust_align=4`)
- **OS / Compiler:** Fedora 45 (`Linux 7.2.11-300.fc45.x86_64`), GCC 16.2.1, Release build
- **Methodology:** Upstream `d3e32515` (with minimal GCC 16 build fixes only) and `e3726f20` were
  benchmarked back-to-back in a shared A/B harness (1 warmup + median of 7 runs on GPU timestamps).
  Values for `d2a45c23` and Wave 6 (`a7f6e7a5`) below were measured back-to-back under the same CPU/GPU power state (`powersave`, ~0.9–1.2 GHz).

| Metric | Upstream (`d3e32515`) | Wave 1 (`e3726f20`) | Wave 4 (`d2a45c23`) | Wave 6 (latest) | vs. Upstream |
|---|---:|---:|---:|---:|---|
| **`Wave64_VectorMath16_x4`** (words / insts) | 7162 / 1449 | 3491 / 706 | 2173 / 435 | **1467 / 307** | **−79.5% / −78.8%** |
| **`Wave64_BdaScalar_x16`** (words / insts / `br`) | 2108 / 490 / 19 | 2160 / 482 / 20 | 1361 / 309 / 6 | **1367 / 311 / 6** | **−35.2% / −36.5% / −68.4%** |
| **`Wave64_CrossHalfUniform`** (words / insts) | 1694 / 342 | 980 / 205 | 1005 / 210 | **1011 / 212** | **−40.3% / −38.0%** |
| **Compile `VectorMath16_x4`** (µs) | 335 | 2353 | 1628 | **1546** | **−5.0% vs Wave 4 (same clock)** |
| **Compile `BdaScalar_x16`** (µs) | 111 | 1516 | 469 | **475** | ~same (+2 FTZ mode words) |
| **Compile `CrossHalfUniform`** (µs) | 150 | 868 | 616 | **627** | ~same (+2 FTZ mode words) |
| **GPU `100× VectorMath16_x4`** (ms) | 2.688 | 2.348 | 1.795 | **1.911** | **1.41× faster (−28.9%)** |
| **GPU `200× Independent_8buf`** (ms) | 0.468 | 0.133 | 0.193\* | **0.185\*** | **2.53× faster (−60.5%)** |
| **GPU `200× PingPong_RAW_WAW`** (ms) | 0.523 | 0.478 | 0.337 | **0.320** | **1.63× faster (−38.8%)** |
| **GPU `100× BdaScalar_x16`** (ms) | 1.378 | 0.496 | 0.274 | **0.274** | **5.03× faster (−80.1%)** |

> \*In `graphics_perf_bench`, `200× Independent CS (8 bufs)` records `b1=40 b2=16` barriers (vs.
> `b1=24` and `0.133 ms` in the standalone A/B harness for `e3726f20`).

In the back-to-back A/B comparison (`d3e32515` → `e3726f20`), Vulkan barrier and `bindPipeline`
counts also dropped sharply:
- `100× VectorMath16_x4`: barriers `200 → 99`, `bindPipeline` `100 → 1`
- `200× Independent_8buf`: barriers `400 → 24`, `bindPipeline` `200 → 1`
- `200× PingPong_RAW_WAW`: barriers `400 → 199`, `bindPipeline` `200 → 1`
- `100× BdaScalar_x16`: barriers `200 → 99`, `bindPipeline` `100 → 1` (`get_bda_pointer` calls `16 → 2`)

> **Trade-off:** First-time shader compilation is slower than upstream because of `SPIRV-Tools-opt`
> (cut down 2.0–5.5× in Wave 2–3). With the shader cache enabled by default, this cost is paid
> only once per shader.

### Battle / Weak-Spot Stress Test Results (Intel Iris Xe, `push_desc=0`)

| Stress Test | Result | Key Measurement |
|---|---|---|
| **SPIR-V 1.3 validation** (`spvtools::Validate`, pre- & post-opt) | **PASS (5/5)** | `BdaScalar_x16`, `HeavyMath_128x`, `MinMax_NonZeroConst`, `MinMax_SignedZeroConst`, `CrossHalfUniform` |
| **BDA 16 KiB page-boundary crossing** (`OpLoopMerge` slow-path) | **PASS** | `17560 == 17560`; partial unmapped 2nd page `46 == 46`; slow-path `0.598 ms` vs fast-path `0.301 ms` (`1.99×`) |
| **Cross-path RAW hazard** (`SSBO write → read-only BDA`) | **PASS** | `4096 == 4096` with narrow `eShaderWrite → eShaderRead \| eShaderWrite` barrier |
| **>64 pending write-buffer overflow** (`60 / 80 / 128` buffers) | **PASS (3/3)** | `0.045 / 0.057 / 0.084 ms` GPU, clean fallback to global hazard |
| **`NMin` / `NMax` bit-exactness** (`NaN`, `±Inf`, `±0`, `±denorm`) | **PASS (20/20)** | Bit-exact under RDNA2 default `float_mode=0` (FTZ) |
| **Descriptor set cache (`200× alternating CS`, 8 bufs)** | **PASS** (`bad=0`) | `vkUpdateDescriptorSets`: **`200 → 8` (−96.0%)**; `GPU=0.325 ms` |
| **Descriptor set cache (`200× same-binding CS`)** | **PASS** | `vkUpdateDescriptorSets`: **`200 → 1` (−99.5%)**; `vkCmdBindDescriptorSets`: **`200 → 1` (−99.5%)** |
| **16 MiB `DWORDX4` full streaming copy** (4,194,304 dwords) | **PASS** (`bad=0`) | **`18.3 GB/s`** R+W vs native `vkCmdCopyBuffer` **`11.5–12.7 GB/s`** |
| **Dynamic `4 KiB` CPU→GPU upload churn** (`100×`) | **PASS** | `1.197 ms` total (`0.012 ms/iter`) |
| **GPU→CPU `ReadMemory` stalls** (`50×`) | **PASS** | `9.307 ms → 9.114 ms` (`0.182 ms/stall`, submit+fence-bound on Iris Xe) |
| **Heavy compute (`20× HeavyMath_128x`)** | **PASS** | `128 WGs × 64 threads × 128 iters`: `0.240 ms` GPU |
| **`S_BUFFER_LOAD_DWORDX16` burst (`ReadConstBufferBurst`)** | **PASS** (`3800 == 3800`) | Compact `OpLoopMerge` slow-path `words=1143`, branches **`18 → 4`** |
| **Nested `Select` / `BitCast` chain collapse** | **PASS** (`valid=1`) | `v_cndmask_b32` chain collapsed to `words=425`, `selects=2`, `bitcasts=1` |

### Verification

- `graphics_perf_bench`: `BDA scalar x16 correctness: OK (sum=2440)` and `PingPong CS: verified OK`.
- Passing unit tests: `shader_cfg_tests`, `scalar_provenance_tests`,
  `resource_materialization_tests`, `resource_tracking_tests`, `movrel_pruning_tests`,
  `shader_structurize_tests`, `memory_tracker_tests`, `page_manager_tests`, `build_flags_tests`,
  `common_tests`.
- Known environment limits: `ShaderRecompilerComputeTests` requires `fragmentShaderBarycentric`
  and `shaderSharedInt64Atomics` (not supported on Iris Xe), and the Qt launcher was not built due
  to missing Qt6/libXext dev packages. `vdecsw_tests` has one pre-existing failure unrelated to
  these changes.

### Reproducing the Benchmark

```bash
cmake -B _Build/linux-no-qt -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DKYTY_BUILD_LAUNCHER=OFF -DSDL_UNIX_CONSOLE_BUILD=ON
cmake --build _Build/linux-no-qt --target graphics_perf_bench -j 4
./_Build/linux-no-qt/graphics_perf_bench
```

For fair A/B game testing against upstream `d3e32515`, pass `--shader-cache` to both builds (and
optionally `--relaxed-shader-float` and `--perf-overlay`).

## Current Status

Development is currently focused on expanding game compatibility and improving boot reliability.
External low-level emulation modules are neither required nor planned.

Windows and Linux are the primary target platforms and receive the most testing.

macOS support is experimental. The emulator is built for x86-64 and runs on Apple Silicon under
Rosetta 2, with Vulkan provided by MoltenVK. A small number of titles have been verified in-game
on Apple Silicon hardware; see [Building on macOS](#building-on-macos).

Community game test results are available in the
[KytyPS5 Compatibility List](https://kytyps5.github.io/compatibility).

## Bugs and Issues

Compatibility, stability, and performance can vary between versions. You may encounter crashes
or graphical glitches, so please include the version you tested when reporting an issue.

## Screenshots

<table align="center">
  <tr>
    <td align="center">
      <strong>Cyberpunk 2077</strong><br>
      <img src="docs/screenshots/ps5-07.png" width="300" alt="Cyberpunk 2077 running in KytyPS5">
    </td>
    <td align="center">
      <strong>MLB The Show 23</strong><br>
      <img src="docs/screenshots/ps5-08.png" width="300" alt="MLB The Show 23 running in KytyPS5">
    </td>
  </tr>
  <tr>
    <td align="center">
      <strong>Astro Bot</strong><br>
      <img src="docs/screenshots/ps5-01.png" width="300" alt="Astro Bot running in KytyPS5">
    </td>
    <td align="center">
      <strong>Saros</strong><br>
      <img src="docs/screenshots/ps5-03.png" width="300" alt="Saros running in KytyPS5">
    </td>
  </tr>
  <tr>
    <td align="center">
      <strong>Neptunia ReVerse</strong><br>
      <img src="docs/screenshots/ps5-04.png" width="300" alt="Neptunia ReVerse running in KytyPS5">
    </td>
    <td align="center">
      <strong>SILENT HILL: The Short Message</strong><br>
      <img src="docs/screenshots/ps5-05.png" width="300" alt="SILENT HILL: The Short Message running in KytyPS5">
    </td>
  </tr>
  <tr>
    <td align="center">
      <strong>Demon's Souls</strong><br>
      <img src="docs/screenshots/ps5-02.png" width="300" alt="Demon's Souls running in KytyPS5">
    </td>
    <td align="center">
      <strong>UFC 6</strong><br>
      <img src="docs/screenshots/ps5-06.jpg" width="300" alt="UFC 6 running in KytyPS5">
    </td>
  </tr>
</table>

<p align="center"><em>And many more...</em></p>

## Notable Forks

These community forks bring KytyPS5 to other platforms.

- [Cosmo/KytyPS5](https://github.com/Cosmo/KytyPS5) — Xbox Series X: Direct3D 12 renderer, sleek
  controller-first interface, and local multiplayer for up to four players.

## Contributing

Testing games and submitting detailed bug reports are useful ways to contribute. Search existing
issues first, then use the **Game Emulation Status Report** template and attach the complete log file.

**Pull requests for general fixes, architectural changes, or refactoring that do not address a concrete bug or launch problem in a specific game will be automatically closed.**

**Large, unfocused commits or pull requests that bundle unrelated changes without a clear purpose or game-related benefit will also be automatically closed.**

Keep each PR focused. Name the affected game, describe the exact problem, and provide evidence showing what the change fixes.

Windows and Linux are the primary target platforms, so changes to shared code should not
introduce regressions on either platform. Changes confined to a platform's own code paths
only need to build on that platform. Because KytyPS5 is still evolving quickly, consider
opening an issue before starting a large change.

### Formatting

Set up the clang-format hook after cloning.

Install `pre-commit` using the method appropriate for your platform:

- **Arch Linux / CachyOS:** `sudo pacman -S pre-commit`
- **Other Linux / macOS / Windows:** `python -m pip install pre-commit`

Then install the Git hook:

```bash
python -m pre_commit install --install-hooks
```

It formats staged `.cpp`, `.h`, and `.inc` files in `src`.

## Developer Information

The PS5 graphics architecture is based on AMD RDNA 2. Use AMD's
[RDNA 2 Instruction Set Architecture Reference Guide (document 70648)](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture)
as the primary instruction-encoding reference when working on shader decoding and recompilation.

Important areas of the codebase:

- [`src/graphics/shader/recompiler`](src/graphics/shader/recompiler) — instruction decoding,
  intermediate representation, control flow, resource tracking, and SPIR-V emission
- [`src/graphics/guest_gpu`](src/graphics/guest_gpu) — PS5 (Prospero) GPU formats and command processing
- [`src/graphics/host_gpu`](src/graphics/host_gpu) — Vulkan host backend and resource management
- [`tests`](tests) — focused memory, shader, and resource-tracking regression tests

The renderer targets Vulkan 1.3. Keep shader changes aligned with both the RDNA 2 ISA semantics and
the Vulkan/SPIR-V validation rules.

## Building

### System requirements

- Windows 10 version 1803, a current Linux distribution, or macOS on Apple Silicon
- A 64-bit x86 processor (on macOS, an Apple Silicon processor with Rosetta 2)
- A Vulkan 1.3-capable GPU with current drivers (on macOS, Vulkan is provided by the bundled
  MoltenVK)

### Build requirements (Windows)

- Git
- CMake 3.22.1 or newer
- Ninja
- Visual Studio 2022 or Build Tools 2022 with the **Desktop development with C++** workload and
  **C++ Clang tools for Windows** component
- Qt 6 for MSVC 2022 64-bit, including Concurrent, Network, and Widgets
- [glslang](https://github.com/KhronosGroup/glslang/releases) (`glslang` or `glslangValidator`) on `PATH`
- Python 3 on `PATH`; the bundled SPIRV-Tools runs it at configure time

The Microsoft C++ compiler (`cl.exe`) is not supported; use `clang-cl`.

Open an **x64 Native Tools Command Prompt for Visual Studio 2022** (or the equivalent Developer
PowerShell), change to the repository root, and initialize the dependencies:

```powershell
git submodule update --init --recursive
```

Configure the project. Replace the Qt path with the version installed on your system:

```powershell
cmake -S . -B _Build/windows -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_PREFIX_PATH="C:/Qt/6.x.x/msvc2022_64"
```

Build the launcher and stage a runnable installation:

```powershell
cmake --build _Build/windows --target launcher
cmake --install _Build/windows --prefix _Build/windows/install
```

The finished application and its runtime dependencies will be placed in
`_Build/windows/install`.

### Building on Linux

Install the toolchain and the libraries the bundled SDL3 needs. Without the audio, Wayland, and
udev development packages, SDL3 quietly configures itself without those backends, and the resulting
build has no working audio or gamepad hotplug support:

```bash
sudo apt-get install --no-install-recommends \
  clang lld ninja-build cmake git glslang-tools python3 pkg-config \
  libgl1-mesa-dev libx11-dev libxcursor-dev libxext-dev libxfixes-dev \
  libxi-dev libxrandr-dev libxss-dev libxtst-dev libxkbcommon-dev \
  libasound2-dev libpulse-dev libudev-dev libdbus-1-dev libwayland-dev wayland-protocols
```

Qt 6 (Concurrent, Network, and Widgets) is required for the launcher. Use your distribution's
packages (`qt6-base-dev`) or an official Qt installation.

```bash
git submodule update --init --recursive

cmake -S . -B _Build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_PREFIX_PATH="$Qt6_DIR"

cmake --build _Build/linux --target launcher --parallel
cmake --install _Build/linux --prefix _Build/linux/install
```

The install step copies the Qt libraries and plugins next to the binaries, so
`_Build/linux/install` runs without a matching system Qt installation. FFmpeg is linked statically
from the pinned [KytyPS5 FFmpeg core](https://github.com/KytyPS5/ext-ffmpeg-core)
release, including VP9 and WebM support. System FFmpeg packages are not required.

To build `kyty_emulator` and the `kyty_tests` target without Qt, use a separate build directory:

```bash
git submodule update --init --recursive

cmake -S . -B _Build/linux-no-qt -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DKYTY_BUILD_LAUNCHER=OFF

cmake --build _Build/linux-no-qt --target kyty_emulator kyty_tests --parallel
```

As on Windows, the MSVC compiler is not used; Clang is required. `cl.exe` is rejected at configure
time.

The CMake source root is the repository root.

### Building on NixOS

A development shell provides Clang, CMake, Ninja, Qt 6, the Vulkan headers, and the SDL3 backend
libraries. Enter it and configure exactly as on other Linux distributions; the shell exports
`CMAKE_PREFIX_PATH` and `QT_PLUGIN_PATH`, so the `-DCMAKE_PREFIX_PATH="$Qt6_DIR"` argument is not
needed:

```bash
nix-shell # or: nix develop
git submodule update --init --recursive

cmake -S . -B _Build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++

cmake --build _Build/linux --target launcher --parallel
cmake --install _Build/linux --prefix _Build/linux/install
```

The configure step downloads the FFmpeg prebuilts and the `xbyak`, `zydis`, `zstd`, and ZArchive
sources, so it needs network access; a fully sandboxed `nix build` would require vendoring those
inputs. A Vulkan 1.3 driver must be available at runtime (on NixOS,
`hardware.graphics.enable = true`).

### Building on Fedora and Fedora Atomic (Bazzite, Bluefin, Silverblue)

On regular Fedora, install dependencies on the host. On Fedora Atomic variants such as Bazzite,
Bluefin and Silverblue, use [Distrobox](https://distrobox.it/) and run the install and build steps
inside the container. Keep the checkout in your home directory so it is shared with the container.
Add `--nvidia` to the create command for hosts using the proprietary NVIDIA driver:

```bash
distrobox create --name kyty-build --image registry.fedoraproject.org/fedora:latest
distrobox enter kyty-build
```

Install the toolchain, Qt 6 and SDL3 dependencies:

```bash
sudo dnf install -y \
  clang lld ninja-build cmake git glslang python3 pkgconf-pkg-config \
  mesa-libGL-devel libX11-devel libXcursor-devel libXext-devel libXfixes-devel \
  libXi-devel libXrandr-devel libXScrnSaver-devel libXtst-devel libxkbcommon-devel \
  alsa-lib-devel pulseaudio-libs-devel systemd-devel dbus-devel \
  wayland-devel wayland-protocols-devel qt6-qtbase-devel
```

From the repository root, follow the launcher configure, build and install steps in
[Building on Linux](#building-on-linux), omitting `-DCMAKE_PREFIX_PATH="$Qt6_DIR"`; CMake finds
Fedora's packaged Qt 6 automatically.

Run `./_Build/linux/install/kyty_launcher` on regular Fedora or inside the container. To launch a
container build from the host, leave the container with `exit`, then run from the repository root:

```bash
distrobox enter kyty-build -- ./_Build/linux/install/kyty_launcher
```

Qt libraries and plugins are bundled. You can also launch directly on a Fedora Atomic host
if its other system libraries are compatible with the container build.

### Building on macOS

macOS builds target x86-64 and run under Rosetta 2 on Apple Silicon, so the PS5's x86-64 game
code executes through the same translation layer as the emulator itself. Prebuilt archives are
attached to releases; the steps below are for building from source.

Requirements:

- An Apple Silicon Mac with Rosetta 2 installed (`softwareupdate --install-rosetta`)
- Xcode (or the Command Line Tools)
- Homebrew packages: `brew install cmake ninja glslang python`
- Qt 6 (Concurrent, Network, and Widgets) with x86-64 support. The official Qt installation is
  universal and works; Homebrew's Qt is arm64-only and will not link

```bash
git submodule update --init --recursive

cmake -S . -B _Build/macos -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=x86_64 \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_PREFIX_PATH="$Qt6_DIR"

cmake --build _Build/macos --target launcher --parallel
cmake --install _Build/macos --prefix _Build/macos/install
```

The build re-signs `kyty_emulator` with the JIT entitlements it needs to execute translated
guest code; no manual signing step is required. When the launcher is built, the installation
also produces `_Build/macos/install/KytyPS5.app` — double-click to launch the GUI.
A flat `kyty_emulator` is kept for CLI usage.

Vulkan comes from MoltenVK. Download `MoltenVK-macos.tar` from the
[MoltenVK releases](https://github.com/KhronosGroup/MoltenVK/releases), then copy
`MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib` next to the flat `kyty_emulator`
(and, for the bundle, into `KytyPS5.app/Contents/Frameworks/`) and sign it with an ad hoc signature:

```bash
codesign --force --sign - _Build/macos/install/libMoltenVK.dylib
# For the bundle (if present):
codesign --force --sign - _Build/macos/install/KytyPS5.app/Contents/Frameworks/libMoltenVK.dylib
codesign --force --sign - _Build/macos/install/KytyPS5.app
```

Release archives already include a signed `libMoltenVK.dylib` (both flat and inside the bundle).

### Regression tests

Build every regression executable and run the registered tests with:

```powershell
cmake --build _Build/windows --target kyty_tests
ctest --test-dir _Build/windows --output-on-failure
```

Use `_Build/linux` instead of `_Build/windows` for a Linux build.

### Visual Studio Code

A ready-made Visual Studio Code setup is included in [`.vscode`](.vscode). It configures CMake
Tools to build the project with Ninja and `clang-cl` and provides launch profiles for both
`kyty_launcher.exe` and `kyty_emulator.exe`. It is Windows-only: VS Code settings cannot select a
compiler per platform, so on Linux configure from the command line as shown above.

Before using it:

1. Install the **CMake Tools** and **C/C++** extensions in Visual Studio Code.
2. Update `CMAKE_PREFIX_PATH` in [`.vscode/settings.json`](.vscode/settings.json) to point to your
   Qt 6 MSVC installation.
3. Update the `--game` path in [`.vscode/launch.json`](.vscode/launch.json) for the
   **Debug kyty_emulator** profile.
4. Open the repository in an x64 Visual Studio developer environment, configure the CMake project,
   and select a launch profile from **Run and Debug**.

## Running

Update your graphics driver before reporting rendering problems.

To use the graphical launcher:

```powershell
.\_Build\windows\install\kyty_launcher.exe
```

```bash
./_Build/linux/install/kyty_launcher
```

```bash
open _Build/macos/install/KytyPS5.app  # or double-click in Finder
```

On first launch, add one or more game folders in the global settings. The launcher searches those
folders recursively for game directories containing `eboot.bin` and ZArchive (`.zar`) game dumps
whose archive root contains `eboot.bin`. Select a detected game and run it from the game list.
ZArchive dumps are mounted read-only and streamed directly; they do not need to be extracted first.

Official release builds include a built-in updater. Leave **Check for updates on startup** enabled,
or click **Check for updates**, then choose **Install Update**. The launcher downloads the package
for your platform from GitHub, checks its SHA-256 checksum, and restarts after installation. Close
any running games first. Settings, saves, patches, and other files outside the release package are
preserved; replacement failures restore the previous files. The installation folder must be writable.
If a package cannot be installed automatically, the updater offers the GitHub release page.
Source builds and builds from forks do not replace themselves with official releases.

The emulator can also be started directly with a legally obtained game directory, ELF file, or
ZArchive dump:

```powershell
.\_Build\windows\install\kyty_emulator.exe --game "D:\Games\ExampleGame"
.\_Build\windows\install\kyty_emulator.exe --game "D:\Games\ExampleGame.zar"
```

```bash
./_Build/linux/install/kyty_emulator --game "/games/ExampleGame"
./_Build/linux/install/kyty_emulator --game "/games/ExampleGame.zar"
```

On macOS, the adjacent flat or app-bundled `libMoltenVK.dylib` is found automatically; no
environment variable is required:

```bash
./_Build/macos/install/kyty_emulator --game "/games/ExampleGame"
```

To override the Vulkan loader, set `SDL_VULKAN_LIBRARY`:

```bash
SDL_VULKAN_LIBRARY=/path/to/libMoltenVK.dylib ./kyty_emulator --game "/games/ExampleGame"
```

Run `kyty_emulator --help` to see the available graphics, logging, validation, profiling, and
debugging options.

### AI Use

AI tools may be used for research, reverse engineering, and development assistance. Contributors
must fully understand, review, and test all code they submit and remain responsible for its
correctness. Repository communication, including pull-request descriptions, code comments, and
issue comments, must come from the human contributor rather than an autonomous AI agent.

Pull requests that include AI-assisted or AI-generated work should disclose the scope of the AI
involvement and describe the human review and testing performed before submission. Unverified or
untested generated changes may be closed without review.

## License

KytyPS5 is licensed under the [GNU General Public License version 2](LICENSE)
(`GPL-2.0-only`).

This project is based on the original [Kyty](https://github.com/InoriRus/Kyty), which was released
under the MIT License. Kyty's original copyright and license notice are preserved in
[`LICENSES/Kyty-MIT.txt`](LICENSES/Kyty-MIT.txt). Third-party components remain subject to the
licenses included with those components.

## Special Thanks

- [InoriRus/Kyty](https://github.com/InoriRus/Kyty) — KytyPS5 is based on a heavily modified version
  of the original Kyty project.
- [shadps4-emu/shadPS4](https://github.com/shadps4-emu/shadPS4) — reference for understanding PS4
  memory behavior, GPU resource aliasing, cache coherency,
  and the AVPlayer implementation.
