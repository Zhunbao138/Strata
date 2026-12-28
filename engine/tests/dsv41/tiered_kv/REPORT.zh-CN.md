# Linux 上的 DeepSeek V4.1 显存、内存与 SSD 三级会话缓存

[英文报告](README.md) · [60 条请求记录](requests.csv) · [缓存事件](events.txt)

**8 个会话轮流使用 4 个活跃槽位时，回访能否复用历史？** 这次访问顺序下，最近的会话能直接复用显存。关闭后备缓存时，其余 7 路需要重新预填充。启用后，7 路均从内存恢复。压低内存预算触发磁盘写入后，同样的 7 路都从磁盘恢复。

## 原型实测

单次测试环境为四张 NVIDIA L40，每张 46,068 MiB，Ubuntu 24.04.5、CUDA 13.4、约 503 GiB 内存。DeepSeek V4.1 Flash IQ1_S 使用 DSpark、TP4 和 4 个槽位。上下文上限 1,048,576 token，实测输入最长 3,004 token。原型基于 `64056e7` 的自定义 balance 构建。下方为该二进制文件的 SHA-256。

`ad76aaf4272f27110ab740abbd4d64c911b9e2a5d58069bf5fb5358869bdcc42`

三组共用该二进制文件，关闭持久化槽位和独立的共享前缀缓存，依次测试关闭后备缓存、192 GiB 内存预算、1 MiB 低预算强制溢写。SSD 预算为 128 GiB。每次请求复用至少 90% 的输入才计为命中。

| 指标 | 关闭 | 192 GiB 内存 | 1 MiB 内存 + SSD |
| --- | ---: | ---: | ---: |
| 首访首字中位数（毫秒） | 1,642.0 | 1,660.9 | 1,692.0 |
| 回访命中 | 1/8 | 8/8 | 8/8 |
| 回访命中来源，显存 / 内存 / SSD | 1 / 0 / 0 | 1 / 7 / 0 | 1 / 0 / 7 |
| 回访复用 / 输入 token | 2,990 / 24,025 | 23,921 / 24,025 | 23,921 / 24,025 |
| 回访 token 复用率 | 12.45% | 99.57% | 99.57% |
| 回访首字中位数（毫秒） | 1,669.1 | 76.7 | 137.6 |
| 最慢回访首字（毫秒） | 1,690.2 | 96.9 | 145.7 |
| 回访快照恢复中位数（毫秒） | — | 5.636 | 35.996 |
| 4 路同时回访命中 | 0/4 | 4/4 | 4/4 |
| 4 路同时回访复用 / 输入 token | 0 / 12,012 | 12,008 / 12,012 | 12,008 / 12,012 |
| 4 路同时回访首字中位数（毫秒） | 6,720.4 | 205.1 | 440.6 |

首字时间从本机提交请求算到第一段非空回答，包含排队、保存、恢复和剩余预填充。恢复中位数只统计每个启用组中 7 次显存以外的回访。SSD 组分配、读取与校验的中位数为 27.564 毫秒，计入恢复时长。正常内存组没有写盘。强制溢写组全程记录 19 次写入，合计 262.75 MiB 对齐载荷，11 次磁盘恢复。控制器暴露的是开启 SSD Smart Path 的非旋转 RAID-1 逻辑卷，未核实物理盘型号。

同一个客户端模拟 8 份历史。先按 A 至 H 首访，随后 H 回访，再按 A 至 G 回访，最后 A 至 D 同时回访。这种顺序可能恰好淘汰下一位即将回访的会话，换序后命中率可能不同。每组对应的 20 个请求返回文本 SHA-256、输入长度和输出长度全部一致。启用后首访略慢。这里只测了一轮短回答延迟，未做 ABBA 吞吐对照、满长测试或与持久化槽位的比较。

### 复测输入

使用流式对话接口，温度 0、种子 4180、关闭思考、输出上限 96 token。两轮回访均使用首访问题和对应的首次回答作为历史。同时回访作为独立分支发出。并发请求的日志交错，CSV 将其来源和恢复耗时留空。

~~~python
tags = ["PINE-584", "MOSS-238", "BIRD-739", "LIME-627", "RUBY-481", "SAND-176", "BLUE-928", "WAVE-357"]
first = [f"Workspace {name}. The deployment tag is {tag}. Keep it for the next question.\n"
         + "The scheduler reads one record and checks the timestamp. " * 295
         + "\nReply with only the deployment tag from the beginning."
         for name, tag in zip("ABCDEFGH", tags)]
followup = "Repeat my deployment tag exactly. No other words."
concurrent = "What is my deployment tag? Return it alone."
~~~

## 公开代码与验证

[独立移植版](https://github.com/Zhunbao138/Strata/commit/5ec252a271dbfb818195c4820bc96fdcde8ff08a)基于上游 `464a7bde8`。活跃会话留在显存，换出的纯文本会话使用原生快照格式，按最长匹配 token 前缀或检查点恢复。公开版移除了原型的运行时测试开关，增加了 cgroup 余量检查，超过整个内存预算的快照直接尝试溢写。上面的 L40 数据来自移植前的原型。

从分支根目录用 Bash 运行，需要兼容 CUDA 的 C++20 编译器、CMake 3.24 或以上、Ninja 和 Python 3。公开代码在本机 Ubuntu 26.04.1、CUDA 13.2 上以 SM89 为目标编译。RTX 5070 Ti 主机通过 4 项 CTest，另有独立主机测试验证匿名文件直接读写。该提交未运行完整模型，未测试其他后端。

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

### 在启动引擎前配置

默认关闭。磁盘测试和溢写需要可信的 Linux 本地文件系统，支持 `O_TMPFILE` 与 `O_DIRECT`，空闲空间超过 32 GiB。每次更换预算后启动新进程。设置 `DS4_TIER_RAM_MIB=0` 可关闭临时后备缓存。下例使用原型的正常预算。

~~~bash
export STRATA_DS4_SLOT_KEEP=0 STRATA_DS4_REUSE=1 STRATA_DS4_SLOT_MIN=1024
export DS4_TIER_RAM_MIB=196608 DS4_TIER_RESERVE_MIB=98304
export DS4_TIER_DIR=/absolute/path/to/trusted/ssd DS4_TIER_SSD_MIB=131072
~~~

`STRATA_DS4_SLOT_KEEP=1` 优先启用原有持久化模式。溢写需要绝对目录和正数磁盘预算。快照预算不含元数据与临时缓冲，内存预留默认为 8 GiB。最多保留 512 份非活跃快照，资源紧张时淘汰旧条目。读写或恢复失败可能触发重新预填充。快照含敏感模型状态，最后一个句柄关闭后释放。不提供重启恢复或租户隔离。客户端仍应发送完整对话历史。
