# DeepSeek V4.1 on Linux with a temporary KV cache in RAM and on SSD

[Chinese report](REPORT.zh-CN.md) · [60 requests](requests.csv) · [Cache events](events.txt)

**What happens when 8 conversations rotate through 4 active slots?** In this trace, the most recent conversation could continue on the GPU. The other 7 had to read their prompts again with parking disabled. All 7 resumed from RAM with parking enabled. Lowering the RAM budget to force SSD traffic allowed the same 7 to resume from disk.

## Prototype measurements

One pass on four NVIDIA L40 cards with 46,068 MiB each, Ubuntu 24.04.5, CUDA 13.4 and about 503 GiB of RAM. DeepSeek V4.1 Flash IQ1_S ran with DSpark, TP4, 4 slots and a 1,048,576-token limit. Actual inputs reached 3,004 tokens. The prototype was a custom balance build based on `64056e7`. Its binary SHA-256 is shown below.

`ad76aaf4272f27110ab740abbd4d64c911b9e2a5d58069bf5fb5358869bdcc42`

All columns use that binary. We disabled persistent slots and separate shared-prefix caching, then tested parking off, 192 GiB of snapshot RAM and a forced 1 MiB spill test, in that order. The SSD budget was 128 GiB. Each request had to reuse at least 90% of its input to count as a hit.

| Measure | Off | 192 GiB RAM | 1 MiB RAM + SSD |
| --- | ---: | ---: | ---: |
| First visit, median first text (ms) | 1,642.0 | 1,660.9 | 1,692.0 |
| Return hits | 1/8 | 8/8 | 8/8 |
| Return hits from GPU / RAM / SSD | 1 / 0 / 0 | 1 / 7 / 0 | 1 / 0 / 7 |
| Reused / input tokens on return | 2,990 / 24,025 | 23,921 / 24,025 | 23,921 / 24,025 |
| Return token reuse | 12.45% | 99.57% | 99.57% |
| Return, median first text (ms) | 1,669.1 | 76.7 | 137.6 |
| Return, slowest first text (ms) | 1,690.2 | 96.9 | 145.7 |
| Median snapshot restore on return (ms) | — | 5.636 | 35.996 |
| 4 concurrent returns, hits | 0/4 | 4/4 | 4/4 |
| 4 concurrent returns, reused / input tokens | 0 / 12,012 | 12,008 / 12,012 | 12,008 / 12,012 |
| 4 concurrent returns, median first text (ms) | 6,720.4 | 205.1 | 440.6 |

First text includes queueing, parking, restores and any remaining prefill, measured over loopback from submission to the first nonempty answer. Snapshot restore times cover only the 7 non-GPU returns in each enabled run. The SSD median includes 27.564 ms for allocation, reading and checksum validation. The normal RAM run wrote no snapshots to disk. The forced run logged 19 writes totaling 262.75 MiB of aligned payload and 11 disk restores across all phases. The controller exposes a nonrotating RAID-1 logical volume with SSD Smart Path enabled. We could not verify the physical drive models.

The requests used 8 synthetic histories on one client. First visits ran A through H. Returns ran H, then A through G. Finally A through D returned concurrently. This order can evict each next conversation before it returns. Different orders can yield different hit rates. Answer text SHA-256 hashes and input and output lengths matched for all 20 corresponding requests in each mode. First visits got slightly slower. These are short-answer latency observations from one pass, without an ABBA throughput comparison, full-context test or comparison to persistent slots.

### Replay inputs

Use streaming chat completions with temperature 0, seed 4180, thinking disabled and a 96-token output limit. Use each original user message and first assistant answer as the history for both return phases. Send the concurrent follow-up as a separate branch. The CSV leaves the source and restore fields empty for concurrent requests because their logs interleave.

~~~python
tags = ["PINE-584", "MOSS-238", "BIRD-739", "LIME-627", "RUBY-481", "SAND-176", "BLUE-928", "WAVE-357"]
first = [f"Workspace {name}. The deployment tag is {tag}. Keep it for the next question.\n"
         + "The scheduler reads one record and checks the timestamp. " * 295
         + "\nReply with only the deployment tag from the beginning."
         for name, tag in zip("ABCDEFGH", tags)]
followup = "Repeat my deployment tag exactly. No other words."
concurrent = "What is my deployment tag? Return it alone."
~~~

## Public code and checks

The [standalone port](https://github.com/Zhunbao138/Strata/commit/5ec252a271dbfb818195c4820bc96fdcde8ff08a) targets upstream `464a7bde8`. It keeps live sequences on GPU, uses the native snapshot format for inactive text sessions, and restores the longest matching token prefix or checkpoint. It removes the prototype’s runtime benchmark switch, checks cgroup headroom, and sends oversized snapshots directly to the spill path. The L40 measurements above predate this port.

From the branch root in Bash, use a CUDA-compatible C++20 compiler, CMake 3.24 or newer, Ninja and Python 3. The public code built locally on Ubuntu 26.04.1 with CUDA 13.2 targeting SM89. All 4 CTest cases passed on an RTX 5070 Ti host. The separate host test exercised anonymous direct I/O. We did not run the full model on this commit or test other backends.

~~~bash
export PATH=/usr/local/cuda-13.2/bin:$PATH
cmake -S engine/src/dsv41 -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_BUILD_TESTS=ON
cmake --build build --parallel 6
ctest --test-dir build --output-on-failure
build/ds4_tier_test "$PWD"
python3 tools/check_no_ggml.py --sources
python3 tools/check_no_ggml.py build/strata-dsv41
python3 tools/check_no_mmq.py build/strata-dsv41
~~~

### Configure before starting the engine

Off by default. Use a trusted local Linux filesystem with `O_TMPFILE` and `O_DIRECT` support and more than 32 GiB free for the disk test and spill path. Run each budget in a fresh process. Set `DS4_TIER_RAM_MIB=0` to disable parking. The example mirrors the prototype’s normal budgets.

~~~bash
export STRATA_DS4_SLOT_KEEP=0 STRATA_DS4_REUSE=1 STRATA_DS4_SLOT_MIN=1024
export DS4_TIER_RAM_MIB=196608 DS4_TIER_RESERVE_MIB=98304
export DS4_TIER_DIR=/absolute/path/to/trusted/ssd DS4_TIER_SSD_MIB=131072
~~~

`STRATA_DS4_SLOT_KEEP=1` selects the existing persistent mode instead. Disk spill needs both the absolute directory and a positive disk budget. Snapshot payload limits exclude metadata and transient buffers. The RAM reserve defaults to 8 GiB. The cache holds up to 512 inactive snapshots and discards old entries under pressure. An I/O or restore failure may require fresh prefill. Snapshot files contain sensitive model state. They disappear on final close. There is no restart recovery or tenant isolation. Keep sending the full conversation history.
