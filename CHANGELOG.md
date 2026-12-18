# Changelog

## Unreleased

## V0.7.5 - 2026-12-18

### Desktop updates

**Windows 10/11 x64** · Download **Caelune-v0.7.5-WIN-EXE.zip**.

1. **Prevent Windows progress file conflicts from aborting runtime installs (#19).** Previously, transient file-sharing conflicts while updating the installer progress snapshot could trigger `WinError 5` and abort an otherwise healthy runtime download or installation. The desktop progress monitor now reads progress files with Windows delete-sharing enabled, and non-critical progress write conflicts retry briefly and degrade safely without interrupting the main download, verification, or installation. Fully downloaded packages whose SHA256 matches the manifest continue to be reused from the local wheel cache on retry.
2. **Fix the crash after a failed runtime installation (#19).** Fixed an unhandled `NameError` in the runtime install progress monitor when an installation failed. Failed installs now display the actual error and diagnostic log path, stop monitoring cleanly, and restore controls so you can retry immediately.
3. **Keep the window responsive when clicking Repair / install (#18).** Clicking **Repair / install** on the Runtime page no longer runs heavy Torch or GPU probing synchronously on the UI thread. Caelune now shows a preparing status immediately, runs environment probing in an isolated background subprocess when needed, prevents duplicate clicks from starting multiple installs, and cleans up background probes if the window closes.
4. **Stricter runtime completion checks and registry protection (#19).** Caelune now waits for both driver validation and `_runtime_components.json` registration to finish before reporting success, verifies that the validated component and target path match the requested install, protects existing component registry files from being overwritten if unreadable or corrupted, detects abnormal installer exits without hanging, and distinguishes between a registration failure, a completed registration whose notification file could not be updated, and an unconfirmed final status.

**Upgrade from 0.7.4** · Close Caelune, extract the entire ZIP into a new folder, and run `Caelune-v0.7.5/Caelune.exe`. Select your existing data directory to keep your indexes, models, and runtime. If a previous runtime or CUDA install was interrupted mid-way, open **Config → Runtime**, click **Repair / install** on the affected component (such as **NVIDIA / CUDA acceleration (optional)**), and restart after it completes. Fully downloaded packages that pass SHA256 verification are reused from cache when still intact; you do not need to delete your data directory, models, or rebuild your indexes for this update.

**Other downloads** · Choose `Caelune-MCP-v0.7.5-win64.zip` for manual MCP setup or `caelune-mcp-win-x64-v0.7.5.mcpb` for compatible clients. Use `caelune-mcp-win-x64-v0.7.5.mcpb.sha256` to verify the bundle. The desktop app reads `latest.json` to check for updates.

### 桌面版更新

**Windows 10/11 64 位** · 桌面用户下载 **Caelune-v0.7.5-WIN-EXE.zip**。

1. **修复 Windows 下安装进度文件冲突导致运行组件安装意外中断（#19）。** 此前在下载或安装运行组件期间，更新进度快照若遇到短暂的文件共享占用，可能触发 `WinError 5` 并直接中止整个安装任务。现在桌面端监控改用支持共享删除的方式读取进度文件，且非关键进度写入发生短暂冲突时会有限重试并安全降级，不再中断主下载、校验或安装流程；重试时，已完整下载且 SHA256 校验通过的安装包仍会从本地缓存直接复用。
2. **修复运行组件安装失败后触发应用异常崩溃（#19）。** 修复了安装失败路径中的未处理 `NameError`。现在安装失败时会正常显示真实错误原因与诊断日志路径，自动停止进度监控并恢复按钮，可直接重新发起修复。
3. **修复点击「修复 / 下载」后界面长时间无响应（#18）。** 在运行组件页面点击 **修复 / 下载** 时，不再在主线程同步执行耗时的 PyTorch 或 GPU 环境探测。程序会立即显示准备状态，需要探测时改由独立后台子进程异步完成，同时防止重复点击启动多个任务，并在关闭窗口时正确清理后台探测。
4. **强化安装完成判定、异常恢复与运行组件登记保护（#19）。** 现在程序会等待驱动校验与 `_runtime_components.json` 组件登记全部完成后才报告成功，严格核对目标组件与安装路径，在已有登记文件损坏或不可读时拒绝覆盖以保护其他已安装组件，能够识别安装进程异常退出避免永久等待，并明确区分“登记失败”“已完成登记但结果通知更新失败”与“最终状态待刷新确认”。

**从 0.7.4 升级** · 退出旧版，将整个压缩包解压到新文件夹，运行 `Caelune-v0.7.5/Caelune.exe`，选择原数据目录即可保留已有索引、模型和运行组件。如果此前在安装运行组件或 CUDA 时中途中断，升级后打开 **配置 → 运行组件**，对对应组件（例如 **N卡 / CUDA 加速（可选）**）重新点击 **修复 / 下载** 并在完成后重启即可。已完整下载且通过 SHA256 校验的安装包通常可直接从缓存复用，无需为本次升级删除数据目录、模型或重新建库。

**其他下载** · 手动接入 MCP 可选 `Caelune-MCP-v0.7.5-win64.zip`，兼容客户端可用 `caelune-mcp-win-x64-v0.7.5.mcpb`，`caelune-mcp-win-x64-v0.7.5.mcpb.sha256` 用于校验该文件。软件通过 `latest.json` 检查更新。

## V0.7.4 - 2026-12-17

### Desktop updates

**Windows 10/11 x64** · Download **Caelune-v0.7.4-WIN-EXE.zip**.

1. **Fix CUDA runtime installation, validation, and recovery (#14).** Previously, installing or repairing CUDA acceleration on a machine that already had the CPU runtime could reuse the existing CPU PyTorch build and still record the runtime as CUDA, leaving GPU acceleration unavailable even after repeated repairs. Caelune now checks the actual installed PyTorch build before incremental repair, falls back to a full CUDA install whenever the build does not match, verifies the installed PyTorch build after installation before marking it valid, and leaves existing working runtimes untouched if a repair fails. The Runtime page also clearly distinguishes between a CPU build mismatch, an unavailable CUDA driver/device, and a failed GPU execution check.
   - **Recovering an affected CUDA setup:** After upgrading to 0.7.4, open **Config → Runtime**, find **NVIDIA / CUDA acceleration (optional)**, click **Repair / install**, and restart Caelune. You do not need to delete your data directory, remove models, or rebuild your indexes.
2. **Accurate index status for PDF, Tika, and mixed libraries (#17).** Libraries that only indexed PDF or Tika documents no longer show a Markdown "semantic vectors still missing" warning when the Markdown library is empty. The Libraries overview now aggregates Markdown, PDF, and Tika sources together, displays ready document counts, separates empty indexes from missing semantic vectors, and reports partial readiness when an enabled source still needs indexing or repair.
3. **Jump directly to the matching snippet in Full Context (#16).** When **Full Context** is open in Results and Details, clicking a search result (including clicking the currently selected row again) or moving through results with the keyboard scrolls directly to that snippet, syncs the outline and section selector, and lightly highlights the target heading without rebuilding the context or changing which results are checked. Clicking an unchecked result shows a brief status hint instead of auto-checking it.
4. **Stop forcing the Activity Log tab during model downloads (#13).** Background model download progress, heartbeats, source fallbacks, and completion updates now write to the Activity Log without pulling you away from the page you are working on. Opening the Activity Log manually still works as before.
5. **Clearer checkboxes across all light and dark themes (#15).** Checkboxes in settings, source directory tables, extension lists, and query result tables now use high-contrast themed borders and checkmarks across all ten light and dark themes, including selected rows, disabled states, partial selection, and 100%–200% UI scaling.

**Upgrade from 0.7.3** · Close Caelune, extract the entire ZIP into a new folder, and run `Caelune-v0.7.4/Caelune.exe`. Select your existing data directory to keep your indexes and models. If you previously installed CUDA acceleration and saw it stay on CPU, run **Repair / install** on **NVIDIA / CUDA acceleration (optional)** under **Config → Runtime** and restart.

**Other downloads** · Choose `Caelune-MCP-v0.7.4-win64.zip` for manual MCP setup or `caelune-mcp-win-x64-v0.7.4.mcpb` for compatible clients. Use `caelune-mcp-win-x64-v0.7.4.mcpb.sha256` to verify the bundle. The desktop app reads `latest.json` to check for updates.

### 桌面版更新

**Windows 10/11 64 位** · 桌面用户下载 **Caelune-v0.7.4-WIN-EXE.zip**。

1. **修复 CUDA 运行时安装、校验与旧异常环境恢复（#14）。** 此前在已安装 CPU 运行时的电脑上安装或修复 CUDA 加速组件时，增量修复可能误复用原有 CPU 版 PyTorch 却仍登记为 CUDA，导致反复修复后依然无法启用 GPU。现在程序在增量修复前会检查实际已安装的 PyTorch 构建类型，不匹配时自动回退为完整 CUDA 安装；安装完成后会校验实际 PyTorch 构建与目标清单一致再写入通过标记，且修复失败时不会破坏原有可用环境。运行组件页面也会更清楚地区分“实际为 CPU 构建”“CUDA 驱动或设备不可用”和“GPU 执行验证失败”。
   - **已遇到该问题的旧版用户如何恢复：** 升级到 0.7.4 后，打开 **配置 → 运行组件**，找到 **N卡 / CUDA 加速（可选）**，点击 **修复 / 下载**，完成后重启 Caelune 即可。无需手动删除数据目录、模型或重新建库。
2. **修正 PDF、Tika 与混合知识库的索引状态显示（#17）。** 仅使用 PDF 或 Tika 建库、Markdown 为空时，知识库页面不再误报「索引已建立（待补建语义向量）」。现在会综合汇总 Markdown、PDF 和 Tika 三个已启用来源的实际状态，直接显示已就绪文档数，区分空索引与缺失语义向量，并在部分已启用来源尚未建库或异常时准确提示「部分索引未就绪」。
3. **点击查询结果时，完整上下文精准跟随定位（#16）。** 在「查询台 → 结果与详情」打开「完整上下文」标签时，点击上方查询结果（含再次点击已选中行）或使用键盘上下切换，下方会自动滚动定位到对应片段并同步目录与轻量高亮，不重建上下文、不抢占焦点，也不会自动改动勾选状态；点击未纳入上下文的结果时会给出轻量提示。
4. **模型下载期间不再反复强制跳转活动日志（#13）。** 后台下载进度、心跳与状态同步仅实时写入活动日志，不再打断你在配置页或其他页面的操作；主动点击查看日志仍可正常跳转。
5. **优化全部明暗主题下的复选框可见性（#15）。** 统一增强设置页、来源目录表格、扩展来源列表和查询结果表格中的复选框边框与勾选标记对比度，覆盖全部 10 套主题的明暗模式、选中行、禁用态、部分选中态以及 100%–200% 界面缩放。

**从 0.7.3 升级** · 退出旧版，将整个压缩包解压到新文件夹，运行 `Caelune-v0.7.4/Caelune.exe`，选择原数据目录即可复用已有索引和模型。此前安装 CUDA 后仍实际走 CPU 的用户，升级后在 **配置 → 运行组件 → N卡 / CUDA 加速（可选）** 重新点击 **修复 / 下载** 并重启即可恢复。

**其他下载** · 手动接入 MCP 可选 `Caelune-MCP-v0.7.4-win64.zip`，兼容客户端可用 `caelune-mcp-win-x64-v0.7.4.mcpb`，`caelune-mcp-win-x64-v0.7.4.mcpb.sha256` 用于校验该文件。软件通过 `latest.json` 检查更新。

## V0.7.3 - 2026-12-15

### Desktop updates

**Windows 10/11 x64** · Download **Caelune-v0.7.3-WIN-EXE.zip**.

1. **Keep your place while reading.** Switching between light and dark themes preserves your position even in a long paragraph. Reading view centers the text on wide screens and gives headings, lists and paragraphs more space. When switching views, the reader tries to keep your selection, including text after emoji. If hiding a Markdown link makes the selection ambiguous, you may need to select the text again.
2. **See what a search is doing.** A progress strip shows the current stage, elapsed time and library number during multi-library searches. A reminder identifies results from the previous search while you wait. The cancel button is easier to spot.
3. **Copy the current context with Ctrl+Shift+C** when no search is running. Ctrl+C still copies selected text. Result cards now separate the score, title, excerpt and source, and the appearance settings group the apply and layout reset buttons together.

**Upgrade from 0.7.2** · Close Caelune, extract the entire ZIP into a new folder and run `Caelune-v0.7.3/Caelune.exe`. Select your existing data directory. This desktop update does not require rebuilding your index or changing your models.

**Other downloads** · Choose the MCP ZIP for manual setup or the .mcpb bundle for compatible clients. Use .sha256 to verify the bundle. The app reads latest.json to check for updates.

### 桌面版更新

**Windows 10/11 64 位** · 桌面用户下载 **Caelune-v0.7.3-WIN-EXE.zip**。

1. **切换明暗主题时保留阅读位置。** 即使读到长段落中间，切换主题也能接着读。宽屏阅读视图将正文居中，标题、列表和段落间距更清晰。切换原文和阅读视图时会尝试保留选区，包括表情符号之后的文字。隐藏 Markdown 链接后，若原选区无法准确定位，可能需要重新选择。
2. **查看查询进度。** 查询时显示当前阶段、已用时间和多库查询进度。等待期间若仍显示上次结果，界面会提示。取消按钮也更醒目。
3. **按 Ctrl+Shift+C 复制当前上下文。** 查询空闲时即可使用，Ctrl+C 仍用于复制选中文字。摘要卡片分层显示评分、标题、摘要及来源，外观设置中的应用和重置布局按钮也集中到同一行。

**从 0.7.2 升级** · 退出旧版，将整个压缩包解压到新文件夹，运行 `Caelune-v0.7.3/Caelune.exe`，选择原数据目录即可。本次桌面更新无需重建索引或更换模型。

**其他下载** · 手动接入 MCP 可选 MCP ZIP，兼容客户端可用 .mcpb，.sha256 用于校验该文件。软件通过 latest.json 检查更新。

## V0.7.2 - 2026-12-15

### Desktop updates

**Windows 10/11 x64** · Download **Caelune-v0.7.2-WIN-EXE.zip** for the desktop app.

1. **Search across libraries faster.** Compatible Markdown libraries can share the query vector within one request when their index versions are known and unchanged. On NVIDIA GPUs, Torch reranking groups passages of similar length. Keyword-only searches with both models disabled skip loading the GPU stack.
2. **Choose when to free memory.** After your first search, the desktop app keeps models loaded by default. Choose 5, 15, 30 (recommended) or 60 idle minutes to release them automatically. Memory pressure can still release models earlier. A local summary keeps timings and counts for up to 200 requests without query or document text.
3. **Preview ten themes in light and dark.** Follow system changes while the app is open, or use the sun/moon button to switch manually and stop following the system. Search fonts by name. Changing themes preserves the text selection and scroll position in the reader. Enter and Shift+Enter move between matches, and Esc returns focus to the text.

**Measured on one RTX 3060** · With two Markdown libraries, BGE-M3 and bge-reranker-v2-m3, the first query took 25.90 s versus 29.64 s on the previous build. The next 11 averaged 9.17 s versus 11.24 s (18.4% less time). All 281 result positions matched in identity, order and content. Scores differed by less than 0.000185 points out of 100. Very close ties or cutoff decisions can vary. Set `OMNICLIP_RERANK_LENGTH_BUCKET=0` before launch to restore the previous batch order. Other hardware and libraries may differ.

**Upgrade from 0.7.1** · Close the app, extract the entire ZIP to a new folder and run `Caelune-v0.7.2/Caelune.exe`. Select your existing data directory and keep the same model and runtime to reuse the index.

**Other downloads** · Use the MCP ZIP for manual setup or the .mcpb bundle for compatible clients. The .sha256 file verifies the bundle. The app reads latest.json for updates.

### 桌面版更新

**Windows 10/11 64 位** · 桌面用户下载 **Caelune-v0.7.2-WIN-EXE.zip** 即可。

1. **加快多库查询。** 同一次查询中，编码配置兼容、索引版本已知且未变化的 Markdown 库可共用查询向量。NVIDIA 显卡使用 Torch 重排时，长度相近的段落会分到同一批处理。关闭向量和重排模型后，纯关键词查询可跳过显卡推理组件的加载。
2. **自行决定何时释放内存。** 首次查询后，桌面端默认持续驻留模型。也可设置空闲 5、15、30（推荐）或 60 分钟后自动释放。内存或显存紧张时仍可能提前释放。本地性能摘要最多保留最近 200 次请求的耗时和计数等信息，不含查询原文或文档正文。
3. **预览 10 套主题的明暗配色。** 软件运行时可跟随系统切换明暗。点击右上角日月按钮可手动切换并停止跟随系统。字体可按名称搜索。切换主题时，阅读区保留选区和滚动位置。按 Enter 或 Shift+Enter 可跳到下一处或上一处匹配，按 Esc 回到正文。

**单台 RTX 3060 实测** · 双 Markdown 库使用 BGE-M3 和 bge-reranker-v2-m3，首次查询从旧版的 29.64 秒降至 25.90 秒，随后 11 次查询平均从 11.24 秒降至 9.17 秒，耗时减少 18.4%。281 个结果位置的条目、顺序和内容均一致。百分制分数差异小于 0.000185 分，极接近的名次和阈值判断仍可能受影响。启动前设置 `OMNICLIP_RERANK_LENGTH_BUCKET=0` 可恢复原分批顺序。其他硬件和知识库的表现可能不同。

**从 0.7.1 升级** · 退出旧版，将整个压缩包解压到新文件夹，运行 `Caelune-v0.7.2/Caelune.exe`。选择原数据目录并沿用相同的模型和运行时，即可复用索引。

**其他下载** · 手动接入 MCP 可选 MCP ZIP，兼容客户端可用 .mcpb，.sha256 用于校验该文件。软件使用 latest.json 检查更新。

## V0.7.1 - 2026-12-13

### Desktop updates

**Windows 10/11 x64** · For the desktop app, download **Caelune-v0.7.1-WIN-EXE.zip**.

1. **Protect your index during cleanup.** If another program held the index open, cleanup could delete the vectors and then fail to remove the database. Caelune now checks for that Windows lock first. If it finds one, it stops before deleting vectors. Close the task using the library and try again.
2. **Lower the risk of a crash while building an index.** Some users saw the window freeze and close when moving around the app during a build. With tooltips enabled, Caelune now lets Windows and Qt handle them without checking every interface event. You can still use the app and see tips. We haven't reproduced the original crash on the affected laptop, so a complete fix remains unconfirmed.
3. **Let short notes finish sooner.** One long passage used to make ONNX process every passage in the group one at a time. Now short neighbours of similar length can run together, up to four on CPU or two on DirectML. Long passages still run individually. Small BGE-M3 samples ran faster on the development PC, including DirectML on an RTX 3060. Full-library performance and Radeon 780M gains are unverified.
4. **See how fast a resumed build ran.** The log now shows how many passages were written this session, how long the vector stage took and the average passages per second. Earlier work no longer needs to be subtracted by hand.
5. **Find real problems more easily.** Repeated warnings about slow batches now appear at most once every five minutes per build. Progress and diagnostics for a possible stall remain available.

**Upgrading from 0.7.0** · Close the old app, extract the entire ZIP into a new folder, run `Caelune-v0.7.1/Caelune.exe` and select your existing data directory. Keep the same model and runtime to reuse your index. No rebuild is needed just for this update.

**Other downloads** · The MCP ZIP is for manual integration. Choose the .mcpb file for compatible clients. The .sha256 file verifies that bundle. The app uses latest.json for update checks. Desktop users can skip all four.

### 桌面版更新

**Windows 10 / 11 64 位** · 使用桌面版只需下载 **Caelune-v0.7.1-WIN-EXE.zip**。

1. **清理前先检查，保护已有索引。** 过去，如果其他程序占着索引数据库，可能出现向量库已经删掉、数据库却删不掉的情况。现在会先检查文件占用，检测到占用就停止清理。关闭占用笔记库的任务或程序后再试即可。
2. **降低建库时操作界面导致闪退的风险。** 有用户在建库时移动鼠标、操作窗口，遇到界面卡住后退出。现在开启悬浮提示时，程序直接交给系统和 Qt 显示提示，省去对每个界面事件的额外检查。建库期间仍可操作界面、查看提示。原故障尚未在那台笔记本上复测，暂不能确认已彻底解决。
3. **长笔记少拖慢短笔记。** 以前，一组文本里只要有一段很长，ONNX 就会把整组逐条计算。现在，相邻且长度接近的短片段可以一起算，CPU 最多 4 条，DirectML 最多 2 条。长片段仍逐条处理。开发机上的 BGE-M3 小样本测试有提速，包括 RTX 3060 的 DirectML 测试。整库和 Radeon 780M 的实际提速幅度尚未验证。
4. **续建速度更容易看懂。** 日志会列出这次实际写入的片段数、生成向量用时和平均每秒处理量，不用自己扣除上次已完成的部分。
5. **减少重复提醒，方便排查问题。** 同一次建库中，普通慢批次警告最多每五分钟记录一次。进度仍会更新，疑似卡住时仍会记录诊断信息。

**从 0.7.0 升级** · 退出旧版，把整个压缩包解压到新文件夹，运行 `Caelune-v0.7.1/Caelune.exe`，选择原数据目录。模型和运行时保持不变，就可以沿用已有索引，无需为本次升级重新建库。

**其他附件** · 手动接入 MCP 可下载 MCP 压缩包，支持扩展包的客户端可选 .mcpb 文件。.sha256 用于校验扩展包，latest.json 供程序检查更新。只使用桌面版可以跳过这四项。

## V0.7.0 - 2026-12-13

### Desktop updates

- Use BGE-M3 with ONNX on CPU or verified DirectML GPUs, including compatible AMD and Intel adapters. NVIDIA users can keep Torch + Auto. Auto allows CPU recovery. A fixed GPU selection prevents retrying inference on CPU.
- Download only the components and compatible files you need. Review size estimates before downloading. Optional ONNX reranking offers FP32 and FP16. Close scores can change order with FP16.
- Large builds now show weighted progress separately from ETA. Under memory pressure Caelune reduces batches or waits. Activity shows execution details and offers a privacy-friendly diagnostic summary.
- Automatic update checks use GitHub. A local marker limits latest.json requests per release. Download counts are approximate and cannot identify unique users.

**Windows x64** · Extract the full Caelune-v0.7.0-WIN-EXE.zip to a fresh folder, launch Caelune.exe and select your existing data directory. Keep your existing runtime and index unless switching embedding runtimes. For ONNX, choose Index & Performance, prepare CPU or verify GPU, save and restart. Rebuild affected indexes after switching embedding runtimes. GPU support depends on drivers, models and memory.

**MCP** · Choose the MCP win64 ZIP for manual setup or the MCPB bundle for compatible clients. latest.json is update metadata.

### 桌面版更新

- 默认 BGE-M3 可使用 ONNX CPU，或通过 DirectML 验证的兼容显卡，包括 AMD、Intel。NVIDIA 用户建议保留 Torch + Auto。Auto 可回退到 CPU，固定显卡时不会自动改用 CPU 重试模型推理。
- 按需下载组件和模型，复用已有兼容文件，下载前显示容量估算。可选 ONNX 重排支持 FP32 和 FP16，分数接近时排序可能略有不同。
- 建库按阶段完成量显示总进度，独立估算剩余时间。资源紧张时缩小批次或等待。活动日志提供实际执行信息和脱敏摘要。
- 自动检查更新访问 GitHub，通过本地标记限制每个版本的 latest.json 请求次数。下载量仅供参考，无法统计独立用户。

**Windows 64 位** · 将 Caelune-v0.7.0-WIN-EXE.zip 完整解压到新目录，运行 Caelune.exe，选择原数据目录。沿用原运行时可保留已有索引。使用 ONNX 时请在「配置 → 索引与性能」准备 CPU 或验证显卡，保存后重启。切换向量运行时后重建相关索引。显卡加速受驱动、模型和内存限制。

**MCP** · 手动部署选 MCP win64 ZIP，兼容客户端可用 MCPB。latest.json 供程序检查更新使用。

## V0.6.0 - 2026-12-12

- Add optional local history, result cards, filters, a reading outline and focus mode.
- Separate Markdown vault warnings from independently configured PDF and Tika sources.
- Add opt-in daily GitHub release checks, a manual check and a version manifest.
- Refresh the English and Chinese interface previews using fictional notes.

- 新增可选本地历史、结果卡片、筛选、阅读目录与专注模式。
- 修正多库查询时 PDF 和 Tika 扩展状态的误提示。
- 增加默认关闭的每日更新检查、手动检查和版本清单，使用虚构笔记更新中英文界面预览。

## V0.5.17 - 2026-12-12

- Show note titles first, search the context picker and reopen completed results from the query page.
- Keep wrapped list items aligned in both readers and fix search highlighting after emoji.
- Scope multi-vault warnings, group query summaries and show structured diagnostics with a raw copy action.
- Improve configuration action sizing and record Tika runtime failures in Activity.

## V0.5.16 - 2026-12-12

- Open source files and folders from the results menu. Adjust reading size and move between passages from the detail and context panes.
- Keep the selected context heading at the top of the reader. Choose an installed interface font and browse separate groups of light and dark themes.
- Show timestamped activity messages with optional detailed diagnostics, and describe unavailable search sources in plain language.
- Help MCP and CLI users find and reconnect to a data directory that already contains an index.

## V0.5.15 - 2026-12-11

- Find indexed documents by filename, title, or relative path in MCP and CLI.
- Scope keyword and semantic retrieval to an indexed document or a relative directory before selecting candidates.
- Report per-vault open, scope, and query timings in structured search results.

## V0.5.14 - 2026-12-11

- Guide MCP and CLI users to the Windows desktop download and show how to connect an existing data directory.
- Read up to eight scoped references in one request, with shared passages, per-reference errors, and a total text budget.
- Choose hybrid or keyword-only retrieval in MCP search.

## V0.5.13 - 2026-12-10

- PDF preflight and indexing retry unusually deep page trees with a bounded traversal. Incremental updates preserve the previous index when a file cannot be parsed and retry it on the next scan.

## V0.5.12 - 2026-12-09

- Extract searchable text from HTML and saved web archives while filtering embedded styles, scripts, navigation and image data. Split long web passages before vector encoding while keeping headings and code examples.
- Incremental Tika updates reprocess previously indexed webpages once after upgrading, including files whose timestamps have not changed.
- Extension tasks keep the stopping state visible until cancellation completes and label the Tika service stop action separately.

## V0.5.11 - 2026-12-09

- PDF extraction adapts worker memory to system headroom and uses page progress to distinguish slow documents from stalled parsing. Large PDFs are no longer rejected solely for crossing the previous file-size or page-count limits.
- Tika streams source uploads and budgets the extracted response in memory. Large HTML and saved web pages can be regrouped into searchable passages, with navigation and similar webpage boilerplate removed.
- Extension vector writes report progress in smaller batches. Interrupted incremental updates remember the files to retry even when the source timestamps have not changed.

## V0.5.10 - 2026-12-08

### Added

- Added `runtime_check_seconds` timing to incremental Markdown watch reindex reports and subprocess telemetry, and added `unchanged_skipped_files`, `parsed_files`, and `reencoded_chunks` counters to `PdfBuildReport` and `TikaBuildReport`.
- Recorded `source_file_sha1` inside Tika's `files.page_properties_json` and added per-pipeline `index_signature.json` compatibility markers alongside `LanceDbVectorIndex.existing_chunk_ids` per-file vector presence verification.

### Performance

- Deferred `_ensure_vector_runtime_ready()` in `OmniClipService.reindex_paths()` until after change detection and cross-file dependency resolution so pure-skip watch batches with unchanged content do not load or probe the Torch/LanceDB runtime.
- Added conditional pre-parse SHA-1 deduplication to `PdfExtensionService.scan_once` and `TikaExtensionService.scan_once`, skipping parser invocation, SQLite chunk rewrites, and vector re-encoding when file bytes are unchanged, parser/vector settings match, and stored text/vector chunks are verified complete (checking SQLite completeness for keyword-only libraries and per-chunk vector existence for vector-enabled libraries).

### Fixed

- Disabled `FILE_NOTIFY_CHANGE_LAST_ACCESS` (`0x20`) on Windows `watchdog` `ReadDirectoryChangesW` watchers so read-only file scans during offline reconciliation no longer re-queue read files as `modified` events while keeping normal writes, same-length/preserved-mtime overwrites, deletions, and renames intact.
- Hardened Tika incremental hashing against mid-extraction file replacement by checking SHA-1 before and after `parse_file_with_tika` and refusing to attach a newer file fingerprint to previously extracted content.

### Compatibility

- Existing Markdown, PDF, and Tika indexes, Runtime components, configuration files, MCP tool IDs, and CLI flags remain compatible; older PDF and Tika indexes lacking compatibility markers or `source_file_sha1` automatically backfill on their first incremental scan without requiring a full rebuild.
- Updated package, Windows, MCP, MCPB, and Registry metadata to `0.5.10`.

## V0.5.9 - 2026-12-08

### Added

- Added multi-vault discovery in `omniclip.status` (`vaults` list and `active_vault_id`) and explicit `vaults` selection in `omniclip.search` while preserving single-vault default behavior when `vaults` is omitted.
- Added the read-only `omniclip.read` MCP tool for expanding matched passages and adjacent chunks via scoped search refs (`v1:<vault_id>:<source_family>:<chunk_id>`) across Markdown, PDF, and Tika sources, using strict read-only SQLite connections (`mode=ro`, `PRAGMA query_only=ON`) for extension stores so concurrent background indexing cannot trigger write locks or FTS backfills.
- Added `--json` output to CLI `status` and `query` (along with `--vaults`, `--mode`, `--threshold`, `--family`, and `--max-snippet-chars`), added the `read <ref>` CLI subcommand, and added read-only `Caelune-MCP cli status|query|read` dispatch without importing Qt.
- Added per-stage timing breakdown (`parse_seconds`, `sqlite_seconds`, `render_seconds`, `vector_seconds`, `repair_seconds`, `total_seconds`), skipped file counts, and re-encoded chunk counts to incremental watch updates.
- Added first-time onboarding and daily-use diagnostics (`setup_state`, `guidance`, `next_steps`), explicit `unavailable_sources` reporting when requested PDF or Tika indexes are disabled, unindexed, or temporarily locked, and `rebuild_state.json` unfinished-build status guidance across MCP and CLI.

### Performance

- Filtered read-only filesystem events (`opened`, `closed_no_write`, `closed`) and skipped redundant SQLite/render/vector recomputation in `reindex_paths` when a note's body hash, chunk layout signatures, and rendered text are unchanged and no repair journal entries exist, while refreshing file `mtime`/`size` in SQLite and still propagating cross-file `((block-id))` dependency updates.

### Fixed

- Fixed `MetadataStore._demote_duplicate_block_ids` falsely demoting a file's own `id:: <uuid>` blocks during incremental file updates by excluding the updated `source_path` from cross-file duplicate checks.
- Fixed MCP hit snippet formatting to preserve newlines and outline indentation instead of flattening whitespace, and made output secret redaction idempotent across multi-stage rendering.
- Isolated PDF and Tika extension service initialization inside `ExtensionQueryBroker` error handling so a locked or unavailable extension database no longer fails Markdown search.
- Fixed startup `Data root` diagnostics in `Caelune-MCP` to report the exact failing path confirmed by the data-root resolver (covering `--data-root`, `CAELUNE_DATA_ROOT`, `OMNICLIP_DATA_ROOT`, and desktop-saved `bootstrap.json` custom data roots) or explicitly state when undetermined—writing `stdio` startup errors to `stderr` only and structured `cli --json` errors to `stdout`—and separated disabled `vector_backend` / explicit `--mode lexical` keyword searches from semantic Runtime failures alongside accurate multi-vault `mixed` `effective_mode` reporting.

### Compatibility

- Existing knowledge bases, indexes, Runtime components, configuration files, and MCP clients remain compatible; `omniclip.read` also accepts legacy 3-segment Markdown refs (`v1:<vault_id>:<chunk_id>`).
- Updated package, Windows, MCP, MCPB, and Registry metadata to `0.5.9`.

## V0.5.8 - 2026-12-07

### Added

- Improved Chinese lexical search for natural-language questions, short terms, and mixed Chinese/English or code queries, with automatic SQLite FTS5 backfill on first open of existing databases (no vector re-embedding required).
- Split long Markdown sections and unusually long single lines into smaller searchable passages while displaying the matched passage directly and preserving distinct matches from the same note in context export.
- Recorded detailed per-stage build timings (`scan`, `indexing`, `rendering`, `vector_load`, `vector_encode`, `vector_prepare`, `vector_write`, `vector_pressure_wait`, and flush counts) in build history and logs.

### Performance

- Reused a persistent, authenticated loopback query subprocess in the desktop app (contained inside a Windows JobObject via suspended spawn binding and automatically exiting after an idle period) so consecutive searches and vault switches keep embedding and reranking models warm.

### Fixed

- Fixed cross-encoder reranking score stretching by replacing batch min-max normalization with explicit per-backend score-space conversion, pre-filtering weak candidates against the search threshold before reranking, and fixing warm already-loaded reranker resource accounting.
- Fixed `balanced` vector rebuild livelock under sustained memory/VRAM pressure by actively flushing staged rows during pressure pauses, making waits cooperatively cancellable, bounding stalled waits with explicit diagnostics, and rejecting immediate retries across both vector and service entrypoints until an active writer exits so existing SQLite/vector indexes and rebuild resume progress stay intact.
- Fixed a Windows MCP stdio deadlock when an external semantic runtime is present by pre-probing runtime acceleration before starting the stdio reader loop.

### Compatibility

- Existing knowledge bases, indexes, Runtime components, model caches, configuration, MCP tool IDs (`omniclip.status`, `omniclip.search`), and Python package name (`omniclip_rag`) remain compatible.
- Existing databases automatically backfill the updated SQLite FTS index on first use (about 90 seconds in testing on ~424,000 chunks; no re-embedding needed). Run a full rebuild when convenient to apply the new Markdown chunking to existing notes.
- Updated package, Windows, MCP, MCPB, and Registry metadata to `0.5.8`.

## V0.5.7 - 2026-12-03

### Security

- Upgraded `pypdf` requirement to `>=7.2.0,<8.0.0` (mitigating `GHSA-5849-834g-hvw5`, `GHSA-5chg-c4f3-fw2p`, and `GHSA-vxwm-8m4v-3m2w`) and isolated PDF preflight and parsing into a reusable worker subprocess over authenticated ephemeral loopback TCP with fail-closed Windows JobObject memory limits and hard per-file timeouts.
- Hardened the Tika sidecar lifecycle: pinned and verified SHA-512 (Tika Server JAR) and SHA-256 (Adoptium JRE archive) checksums, replaced raw zip extraction with Zip Slip/symlink/size-guarded extraction, restricted binding to `127.0.0.1` with `-Xmx1024m`, eliminated foreign port adoption, and added connection-level TCP peer PID verification before sending document payloads.
- Blocked out-of-root symlink escapes across Markdown, PDF, Tika, and watch scanners, and purged stale out-of-root indexed records during incremental scans.
- Added strict root-containment guards for runtime layout updates, model cache directories, runtime cleanup, and bundled Python ZIP extraction (with pinned SHA-256 verification), and expanded output secret redaction patterns (GitHub tokens, AWS keys, PEM private keys).

### Fixed

- Added atomic JSON writes with `.bak` fallback recovery for application configuration and data-root bootstrap files so truncated configs no longer prevent desktop startup.
- Fixed Windows directory existence checks (`GetFileAttributesW` 64-bit `ctypes` typing) and `run_hidden` `input=` handling / pipe-deadlock risks affecting clipboard copy and hidden subprocesses.
- Added transactional rollback, generalized crash recovery across canonical, versioned, and legacy registered runtime layouts, and an OS-level cross-process `runtime_update_lock` shared by startup updates, registry clears, and UI runtime cleanup (fixing a shadowed `runtime_layout` import in `ConfigWorkspace._clear_runtime_component`).
- Bound Windows download workers to unnamed JobObjects via `CREATE_SUSPENDED` + `AssignProcessToJobObject` + `ResumeThread`, verified full process-tree termination (`ActiveProcesses == 0`) before source switching, and enforced an OS-level download target lock in both the UI and worker to prevent concurrent writes on manual retry.
- Escaped SQLite `LIKE` wildcards (`\`, `%`, `_`), bounded extension zero-hit fallback chunk fetches, fixed `RuntimeProbeWorker` cleanup ordering and NVML `ctypes` typing, and added threaded stdout pumping for timeout enforcement in `install_runtime_driver`.

### Compatibility

- Retrieval scoring, ranking weights, index schemas, MCP tool IDs (`omniclip.status`, `omniclip.search`), and Python package name (`omniclip_rag`) are unchanged.
- Existing knowledge bases, indexes, Runtime components, model caches, configuration, and UI settings remain compatible.
- Updated package, Windows, MCP, MCPB, and Registry metadata to `0.5.7`.

## V0.5.6 - 2026-08-08

### Fixed

- Fixed cross-encoder reranking dropping PDF and Tika source metadata while replacing relevance scores, so reranked results retain their source family, file kind, display label, and PDF page number.

### Compatibility

- Retrieval scoring, ranking weights, model selection, and index formats are unchanged.
- Existing knowledge bases, indexes, Runtime components, model caches, configuration, and UI settings remain compatible.
- No model redownload, Runtime reinstall, or index rebuild is required solely for this update.

## V0.5.5 - 2026-08-04

### Changed

- Updated the public Chinese product name to `凯露恩` across the desktop UI, repository documentation, release notes, website accessibility metadata, and Wiki copy.
- Updated copyright, repository-owner references, and legacy MCP migration wording to the canonical `EllisMorrow` identity while preserving stable data contracts and MCP tool IDs.
- Updated package, Windows, MCP, MCPB, Registry, setup examples, and release metadata to `0.5.5`.
- Kept the self-updating GitHub Release badge as the single README version indicator and aligned its regression coverage across both README files.

### Compatibility

- Existing knowledge bases, indexes, Runtime components, model caches, configuration, and UI settings remain compatible.
- The Python package remains `omniclip_rag`, and the MCP tool IDs remain `omniclip.status` and `omniclip.search`.
- MCPB-aware clients upgrading from a pre-Caelune package still require the documented one-time removal of the legacy extension before installing the current package identity.

## V0.5.4 - 2026-08-03

### Added

- Added per-knowledge-base live-watch backlog progress and dynamically recalculated completion-time estimates for batches containing more than three pending files.
- Added activity-log stages for offline reconciliation, live batches, retained repair work, retries, progress, and completion.
- Added regression coverage for startup reconciliation, Watchdog add/modify/delete events, bounded repairs, fair multi-vault scheduling, and ETA updates.

### Changed

- Changed offline live-watch reconciliation to use bounded batches instead of allowing one large knowledge base to monopolize the semantic worker.
- Changed live file events to take priority over historical backlog and repair work, so the note currently being edited is indexed first.
- Changed multi-vault semantic indexing to use a fair FIFO gate, giving each knowledge base a turn instead of repeatedly favoring one source.
- Increased only the file count of large backlog batches to amortize model-process startup cost; the existing vector encode and resource limits remain unchanged.
- Updated package, Windows, MCP, MCPB, Registry, and setup metadata to `0.5.4`.

### Fixed

- Fixed live watch appearing idle after files changed while Caelune was closed.
- Fixed stale or oversized repair queues repeatedly delaying new edits and retaining invalid paths.
- Fixed a continuously busy knowledge base starving another selected knowledge base of incremental-indexing turns.
- Fixed long multi-file updates providing no useful indication of completed work, remaining work, or estimated time.

### Compatibility

- Existing knowledge bases, indexes, Runtime components, model caches, watch settings, and UI settings remain compatible.
- No model download, Runtime reinstall, or full index rebuild is required solely for this update.
- The Python package remains `omniclip_rag`, and the MCP tool IDs remain `omniclip.status` and `omniclip.search`.

## V0.5.0 - 2026-08-01

### Changed

- Renamed the public English product identity from `OmniClip RAG` to `Caelune` and the Chinese product name from `方寸引` to `凯露恩`.
- Renamed the Windows desktop and MCP executables, release archives, package metadata, website, documentation, and current MCP Registry metadata to the Caelune identity.
- Changed fresh installations to use `%APPDATA%\Caelune-default` and `%APPDATA%\Caelune\bootstrap.json`.
- Added the public `CAELUNE_DATA_ROOT`, `CAELUNE_BOOTSTRAP_PATH`, and `CAELUNE_RUNTIME_ROOT` environment-variable names.

### Compatibility

- Existing `%APPDATA%\OmniClip RAG` environments, bootstrap pointers, Runtime locations, and `OMNICLIP_*` environment variables remain readable so an upgrade does not detach existing knowledge bases or models.
- The Python import package `omniclip_rag`, stored index filenames, and MCP tool IDs `omniclip.status` / `omniclip.search` remain stable compatibility contracts.
- Historical release notes and architecture records keep their original names so old versions and migration evidence remain accurate.

### Documentation

- Reworked the English and Chinese README files, website metadata and illustrations, setup guides, examples, and third-party notices for the new identity.
- Added [RELEASE_NOTES_v0.5.0](releases/RELEASE_NOTES_v0.5.0.md) with migration, artifact, and privacy guidance.

## V0.4.13 - 2026-07-30

### Added

- Added [RELEASE_NOTES_v0.4.13](releases/RELEASE_NOTES_v0.4.13.md) for the event-driven live-watch and disposable incremental-indexing release.
- Added a configurable live-watch quiet period, defaulting to 10 seconds, so repeated edits to the same files are merged into one incremental update after editing settles.
- Added an isolated Markdown watch-reindex worker mode so parsing, embedding, and vector writes run outside the GUI process and release Windows Commit, RAM, and CUDA memory when each batch exits.

### Changed

- Changed visible app/package metadata and MCP setup examples to `v0.4.13`.
- Changed Markdown `watchdog` mode to use filesystem events after one startup reconciliation instead of recursively rescanning every watched vault on every interval.
- Changed multi-vault incremental updates to run one isolated semantic worker at a time, preventing two watched vaults from loading duplicate GPU models concurrently.
- Changed the old “watch interval” setting into an explicit “quiet time before update” control; forced polling remains available only as a compatibility fallback.
- Changed Markdown vault traversal to exclude generated history and recovery trees such as `.stversions`, `logseq/bak`, `logseq/.recycle`, and `logseq/.tine-trash`.

### Fixed

- Fixed idle live watch continuously consuming CPU, disk I/O, and temporary memory despite receiving no file events.
- Fixed completed or stopped live-watch sessions retaining large Torch/model allocations in the desktop process.
- Fixed Logseq backup, version-history, recycle, and conflict files repeatedly triggering unnecessary embedding work.

## V0.4.12 - 2026-07-30

### Added

- Added [RELEASE_NOTES_v0.4.12](releases/RELEASE_NOTES_v0.4.12.md) for the adaptive Reranker-resource and visible query-stage release.
- Added model-aware Reranker resource diagnostics containing the measured model weight, estimated activation budget, and live Commit, physical-memory, and CUDA-memory values.
- Added concise query-stage labels to the status button beside Search, including lexical recall, semantic recall, fusion, reranking, finalization, context packing, and fallback stages.
- Added a persistent failed-query state so a failure cannot be mistaken for the previous successful query.
- Added per-vault live-watch stopping states and authoritative worker-exit tracking.

### Changed

- Changed visible app/package metadata and MCP setup examples to `v0.4.12`.
- Changed the Windows desktop release archive name to include the explicit `WIN-EXE` label so end users can distinguish it from MCP packages.
- Changed Auto Reranker admission from a universal 10 GiB Commit floor to an adaptive estimate based on the active model and live machine resources.
- Changed the score-threshold and result-limit controls to keep each numeric field immediately beside its label.
- Changed isolated query-worker cleanup so completed, cancelled, and failed children are explicitly waited on and reaped.
- Changed the global live-watch stop action to target every actual running watcher, independent of later vault-selection changes.
- Changed live-watch scanning, rendering, and vector updates to honor cooperative stop requests at safe repairable checkpoints.
- Changed PDF/Tika directory status reloads and indexed-source summaries to run in a coalesced background refresh instead of the Qt UI thread.

### Fixed

- Fixed healthy machines being prevented from running the Reranker despite having enough Commit, physical memory, and CUDA memory for the actual model.
- Fixed the compact query-state button showing only a percentage instead of the stage doing the work.
- Fixed a failed query reverting to the prior completed-state chip.
- Fixed wide Query Console layouts stretching large empty gaps between numeric labels and their input fields.
- Fixed multi-vault live-watch stop omitting listeners when the selected-vault set no longer matched the running-vault set.
- Fixed per-vault stop buttons accepting duplicate stop requests and continuing to display queued updates after entering the stopping state.
- Fixed application shutdown clearing live-watch bookkeeping before worker threads had been given time to exit.
- Fixed PDF/Tika directory actions completing their background work and then freezing the interface during synchronous state and source-summary refreshes.

## V0.4.11 - 2026-07-30

### Added

- Added [RELEASE_NOTES_v0.4.11](releases/RELEASE_NOTES_v0.4.11.md) for the Windows Commit-pressure and semantic-query recovery release.
- Added a CPU semantic-retrieval retry without Reranker before the existing last-resort lexical-only recovery.
- Added Query Console instructions for resolving low Windows Commit headroom, including closing memory-heavy applications, keeping Auto selected, enabling automatic paging-file management or increasing the paging file, and restarting when needed.

### Changed

- Changed visible app/package/release metadata to `v0.4.11` across the desktop app, MCP line, setup examples, release notes, and packaging metadata.
- Changed Auto-device Reranker behavior so low Commit headroom skips only second-pass reranking while CUDA vector semantic recall remains active.
- Changed disposable query workers to leave process-level model reclamation to Windows after the result is safely written.
- Changed active Reranker release so cached model references are dropped without first migrating large CUDA models back to CPU.
- Changed the low-Commit Query Console guidance to state that Runtime and model reinstallation are not required.

### Fixed

- Fixed native `c10.dll` access violations caused by moving the Reranker model from CUDA to CPU while a query worker was exiting.
- Fixed native `torch_cpu.dll` access violations caused by loading the Reranker after the vector model had reduced Windows Commit headroom to an unsafe level.
- Fixed a semantic-process crash falling directly to lexical-only retrieval even when a clean CPU semantic retry could still complete the query.
- Fixed low-Commit warnings incorrectly showing generic model repair/reinstallation advice.

## V0.4.10 - 2026-07-29

### Added

- Added [RELEASE_NOTES_v0.4.10](releases/RELEASE_NOTES_v0.4.10.md) for the Runtime state-synchronization and query-process isolation candidate release.
- Added a query subprocess protocol with progress reporting, typed result serialization, native-crash detection, and one clean lexical-only recovery attempt.

### Changed

- Changed visible app/package/release metadata to `v0.4.10` across the desktop app, MCP line, setup examples, release notes, and packaging metadata.
- Changed startup query readiness so searches remain disabled until the automatic Runtime status probe finishes.
- Changed safe startup so it still runs the isolated status-only Runtime probe while continuing to suppress semantic prewarming.
- Changed desktop shutdown so an active query subprocess is terminated instead of being orphaned.
- Changed the Auto-device Windows memory preflight to intervene only near the commit limit (less than 2 GiB commit headroom, at least 98% commit usage, or less than 2 GiB physical memory available); the isolated process and CUDA OOM recovery remain active.
- Changed the Query console hint area and Activity log to show measured resource values, exact normal-operation requirements, and retained Reranker error details.
- Changed the desktop shell to use separate Query Console, Results & Details, Config, and Activity Log tabs, with all log-focus actions routed to the new top-level Activity Log page.
- Changed the global header collapse control into a right-aligned tab-row action; collapsed mode now hides the entire header instead of leaving partial title and language controls visible.
- Added a compact query-state button immediately after the Query action for idle, blocked, progress, and completed states.

### Fixed

- Fixed the Start page retaining a stale `runtime needs repair` state until the Runtime page was refreshed manually.
- Fixed native PyTorch, SentenceTransformer, and CrossEncoder access violations terminating the entire Qt desktop process during a query.
- Fixed lexical-only recovery paths importing the semantic runtime solely to populate diagnostic metadata.
- Fixed multi-vault queries discarding the first Reranker exception and showing only a non-actionable circuit-open skip for later vaults.
- Fixed healthy Windows memory snapshots being mislabeled as `system_memory_to_cpu`, and fixed CPU-hosted NumPy result arrays being mistaken for CPU model execution after successful CUDA inference.
- Migrated the official MCP Registry discovery identity to `io.github.EllisMorrow/omniclip-rag-mcp` after the GitHub account rename, while retaining the legacy MCPB manifest identity for installed-client upgrade compatibility.

## V0.4.9 - 2026-07-29

### Added

- Added [RELEASE_NOTES_v0.4.9](releases/RELEASE_NOTES_v0.4.9.md) for the isolated Runtime detection, startup scheduling, status-truth, and application-icon release.
- Added an explicit `runtime detecting…` state that begins automatically after the first window is shown and updates the Start and Runtime pages without a manual refresh.
- Added isolated startup worker modes for Runtime validation and the initial workspace status snapshot.

### Changed

- Changed visible app/package/release metadata to `v0.4.9` across the desktop app, MCP line, setup examples, release notes, and local packaging metadata.
- Changed startup scheduling so Runtime detection finishes before the initial workspace snapshot, followed by staggered Markdown, extension-source, and Tika refreshes.
- Changed full Tika format-catalog parsing to run only when the format picker is opened instead of during first-window initialization.
- Changed public GitHub links to the canonical `EllisMorrow/OmniClip-RAG` repository while retaining the then-existing Registry identity for version continuity.
- Changed the Windows application icon to a simpler flat ring-and-spark design that remains recognizable at small sizes.

### Fixed

- Fixed the remaining post-first-paint pause caused by in-process service initialization, simultaneous background jobs, and startup-time Tika JAR catalog parsing.
- Fixed the Runtime status race that required users to click `刷新检测` after every launch before the Start page recognized an installed Runtime.
- Fixed structural Runtime detection reporting complete-but-unverified installations as missing.
- Fixed PDF/Tika source rows collapsing enabled-but-unbuilt and not-yet-confirmed index states into misleading status labels.

## V0.4.8 - 2026-04-20

### Added

- Added [RELEASE_NOTES_v0.4.8](releases/RELEASE_NOTES_v0.4.8.md) for the startup responsiveness and extension-source removal release.

### Changed

- Changed visible app/package/release metadata to `v0.4.8` across the desktop app, MCP line, setup examples, release notes, and local packaging metadata.
- Changed the row-level delete action in `拓展格式 > PDF / Tika` source directories from a pure “clear index” action into a true “remove source” action that removes the directory from extension settings after cleaning its matching extension index/state data.
- Changed desktop startup initialization so heavyweight Runtime-management refreshes and extension-source summary rebuilds no longer block the first paint of the packaged GUI shell.

### Fixed

- Fixed the packaged desktop startup freeze where the first window could enter a Windows “not responding” state while synchronous Runtime/extension refresh work was still running on the main thread.
- Fixed the PDF/Tika source-directory management gap where a source could clear its extension index but still remain stuck in the UI registry with no direct way to remove it cleanly.

## V0.4.7 - 2026-03-26

### Added

- Added [RELEASE_NOTES_v0.4.7](releases/RELEASE_NOTES_v0.4.7.md) for the bundled-Python Runtime hardening and local model compatibility release.
- Added a bundled-Python Runtime installation path that no longer requires users to preinstall system Python before bringing up local semantic Runtime components.
- Added a fully locked wheel-manifest flow for Runtime components, plus stage-level progress/heartbeat output and structured diagnostics during download, verification, installation, and validation.

### Changed

- Changed visible app/package/release metadata to `v0.4.7` across the desktop app, MCP line, README badges, setup examples, release notes, and example client configs.
- Changed Runtime installation semantics from “let pip resolve on site against whatever Python is present” to “use the bundled Python and install from an application-owned manifest-defined wheel set”.
- Changed Runtime UI semantics on non-NVIDIA machines so CUDA components remain non-required but can still be downloaded or repaired manually for installation-chain testing without being misreported as `CUDA ready`.

### Fixed

- Fixed the `vector-store` CPU Runtime install break caused by pinning `onnxruntime==1.24.0`, which is no longer available on the current index line.
- Fixed the black-box Runtime install experience where long downloads could look frozen even while work was progressing, by exposing stage transitions, per-artifact counts, and heartbeat output.
- Fixed the local `BAAI/bge-m3` build failure on some machines where `transformers==4.57.2` could treat local `config.json` metadata as an object and crash with `'dict' object has no attribute 'model_type'`.

## V0.4.6 - 2026-03-26

### Added

- Added [RELEASE_NOTES_v0.4.6](releases/RELEASE_NOTES_v0.4.6.md) for the Markdown multi-vault UI wording, tab-order, and hover-help polish release.
- Added a global UI-level hover-help preference so themed tooltip hints can be enabled or disabled without restarting the app.

### Changed

- Changed visible app/package/release metadata to `v0.4.6` across the desktop app, MCP line, README badges, setup examples, release notes, example client configs, and Registry-facing release URLs.
- Changed the configuration tab order to the current product flow: `开始 -> 设置 -> Runtime -> 拓展格式 -> 检索强化 -> UI -> 数据`.
- Changed the Markdown source-directory console wording from `当前 / 启用` to the clearer `主库 / 纳入范围`, while keeping the existing single-primary plus multi-selected-range data model intact.
- Changed the in-app quick-start and guide copy so they now describe the current software structure: data root first, then MD source directories, then Runtime/model readiness, then preflight/build/search.

### Fixed

- Fixed the growing UI cognition gap where the multi-vault Start page had already evolved beyond the old single-vault wording but the labels, guide text, and page order still reflected earlier app structure.
- Fixed the lack of a consistent, theme-aligned hover-help layer by routing tooltip styling and fast-display behavior through one app-wide control surface instead of scattered default Qt tooltips.

## V0.4.5 - 2026-03-25

### Added

- Added [RELEASE_NOTES_v0.4.5](releases/RELEASE_NOTES_v0.4.5.md) for the extension oversized-routing and issue-log hardening release.
- Added file-level extension issue reports under `workspaces/<workspace>/extensions/<pipeline>/logs/issues/<build_id>.jsonl`, so regrouped oversize carriers, structured skips, and parse/runtime failures can be audited after a build instead of being reduced to one vague UI hint.

### Changed

- Changed visible app/package/release metadata to `v0.4.5` across the desktop app, MCP line, README badges, setup examples, release notes, example client configs, and Registry-facing release URLs.
- Changed oversized extension handling from one-size-fits-all skipping into a stable split contract: text-heavy carriers such as `PDF / DOC / DOCX / EPUB / TXT / RTF / ODT / EML / MSG` now regroup oversize parse results before indexing, while structured/noisy carriers and unknown Tika formats are skipped before they can poison indexes or stall vector writes.
- Changed extension activity feedback so builds now summarize regrouped oversize text carriers, structured oversize skips, and the exact issue-log path without spamming one line per file.

### Fixed

- Fixed the long `Tika write_vector` stall pattern where oversized `.mhtml`-style pages could keep an incremental build visually pinned around `92%` by letting oversized structured inputs exit the indexing path before vector writes.
- Fixed the silent diagnosability gap where users could see `skipped` counts but still had no durable per-file reason log telling them which file was regrouped, skipped, or failed and why.

## V0.4.4 - 2026-03-24

### Added

- Added [RELEASE_NOTES_v0.4.4](releases/RELEASE_NOTES_v0.4.4.md) for the extension-format hardening and observability release.
- Added the persistent extension-build control plane around `PDF / Tika`, including dedicated build state, build lease, diagnostics/watchdog records, and the in-repo execution blueprint [扩展建库强化总计划](plans/扩展建库强化总计划.md).
- Added truthful extension preflight/build activity feedback for slow or single-file jobs, including lightweight PDF inspection, real preflight progress events, busy-bar fallbacks, and elapsed-time surfacing in the Qt shell.

### Changed

- Changed visible app/package/release metadata to `v0.4.4` across the desktop app, MCP line, README badges, MCP setup examples, release notes, and Registry-facing release URLs.
- Changed extension-format build control so PDF/Tika indexing now reuse a stronger build-control contract with honest progress payloads, cancellation/interruption awareness, resumable state, and explicit `READY/query_ready/vector_ready` truth instead of thin fire-and-forget tasks.
- Changed PDF preflight from a quasi-build text-extraction path into a lightweight metadata/page inspection path, keeping exact page counts while making preflight substantially faster and more observable.

### Fixed

- Fixed the packaged PDF preflight false negative where frozen EXE builds could report `pypdf` unavailable only because package metadata was missing, even when the parser code itself was present.
- Fixed extension preflight/build visibility so global PDF/Tika tasks no longer look frozen for long stretches with fake `0%/100%` jumps and no clear current-file activity.
- Fixed remaining public-doc hygiene by replacing tracked local absolute example paths with neutral install-path examples before the next GitHub push.

## V0.4.3 - 2026-03-23

### Added

- Added [RELEASE_NOTES_v0.4.3](releases/RELEASE_NOTES_v0.4.3.md) for the semantic-query honesty, active-data-root download, and release-hardening update.
- Added a dedicated `OmniClipRAG-MCP.spec` packaging target so the formal `GUI + MCP ZIP + MCPB` release chain can be rebuilt from the repository without depending on an external missing file.
- Added a visible multi-source model/reranker download chain for China-first environments, including ModelScope-first automatic download, live terminal output, heartbeat logging, and delete-model controls.

### Changed

- Changed visible app/package/release metadata to `v0.4.3` across the desktop app, MCP line, README badges, MCP setup examples, release notes, and Registry-facing release URLs.
- Changed semantic bootstrap behavior so a healthy local semantic stack can automatically restore `vector_backend=lancedb`, while the overview chips explicitly distinguish lexical-only readiness from missing semantic vectors.
- Changed GUI/MCP query honesty so `vector_backend=disabled`, missing vector tables, and degraded semantic fallback are surfaced as explicit warnings instead of being silently presented like full hybrid retrieval.
- Changed automatic model and reranker downloads so target directories, logs, and runtime/model side effects always follow the current active data root instead of falling back to the default AppData root.

### Fixed

- Fixed the false "Markdown vector index missing" query warning when the real problem was that semantic retrieval had been disabled in config instead of the index being absent.
- Fixed the packaged download worker crash in frozen EXE mode where ModelScope/tqdm could fail with `'NoneType' object has no attribute 'write'` when stdio streams were unavailable.
- Fixed the release-chain drift where `build.py` expected `OmniClipRAG-MCP.spec` but the repository no longer carried the file, leaving MCP EXE and MCPB builds structurally incomplete.
- Fixed remaining public-doc hygiene issues by removing tracked personal absolute-path examples from architecture/planning records before the next GitHub push.

## V0.4.2 - 2026-03-20

### Added

- Added a unified `active_data_root` bootstrap model so the current environment root now governs config, logs, cache, models, main Runtime, Tika Runtime, and workspace state together.
- Added a restricted GUI recovery shell for unavailable or invalid data roots, with plain-language recovery guidance, saved-root switching, and explicit retry/switch flows.
- Added classic UI themes (`Sepia`, `Nord`, `Solarized Light`, `Solarized Dark`, `Graphite`), compact query-desk collapse, and refreshed icon assets across runtime and packaged builds.
- Added [RELEASE_NOTES_v0.4.2](releases/RELEASE_NOTES_v0.4.2.md) and updated top-level docs to expose the public GitHub Pages website.

### Changed

- Changed startup resolution so GUI, launcher, headless bootstrap, Runtime selection, and MCP all converge on one bootstrap/data-root truth instead of mixing default-path guesses and partial config inference.
- Changed data-directory UX from a plain path field into an environment switcher with preflight classification, saved-root management, controlled restart, and recovery-mode entry when the active root is unavailable.
- Changed the MCP release line, docs, examples, and Registry metadata references to `v0.4.2`, keeping the MCP ZIP and MCPB assets aligned with the same shared startup/data-root chain as the desktop app.
- Changed release/documentation metadata to `v0.4.2`, including README badges, package metadata, MCP setup examples, and release notes.

### Fixed

- Fixed shared startup drift where tests or secondary entry points could poison the active data-root pointer or leave GUI/MCP/runtime behavior split across different root assumptions.
- Fixed the UX failure mode where a broken active data root could trap GUI users outside the app instead of providing a repairable shell.
- Fixed remaining desktop polish gaps around query-desk compact mode, saved data-root cleanup, and icon consistency across packaged/runtime surfaces.

## V0.4.1 - 2026-03-18

### Added

- Added the first Registry publishing line for OmniClip MCP, including a formal root [server.json](server.json), a dedicated MCPB bundle flow, and a release-time SHA256 handoff path for the official MCP Registry.
- Added [scripts/build_mcpb.ps1](scripts/build_mcpb.ps1) to package `OmniClipRAG-MCP.exe` into a Windows binary MCPB bundle, validate the manifest, unpack the artifact again, and regenerate Registry metadata from the same source of truth.
- Added [RELEASE_NOTES_v0.4.1](releases/RELEASE_NOTES_v0.4.1.md), Registry-oriented MCP guidance in [MCP_SETUP.md](MCP_SETUP.md), and a persistent in-repo execution record for the Registry publishing line.

### Changed

- Changed the MCP release strategy away from the deprecated `modelcontextprotocol/servers` README path and toward the official MCP Registry / MCPB route.
- Changed the English README first screen to expose a `TL;DR: MCP Quickstart`, while the Chinese README keeps the existing product voice and adds only a lightweight MCP entry point near the top.
- Changed MCP example configs and packaged support files to `v0.4.1`, including the OpenClaw example in the shipped MCP bundle.
- Changed the visible app/package version metadata to `v0.4.1`.

### Fixed

- Fixed the future Registry publication risk of trying to reuse `v0.4.0` for an immutable first metadata publish by reserving `v0.4.1` as the first Registry-facing version.
- Fixed potential packaging drift between README copy, Registry metadata, MCPB file names, and release URLs by centralizing MCP Registry naming/description rules in one Python metadata layer.

## V0.4.0 - 2026-03-17

### Added

- Added the first MCP server line for OmniClip RAG, including a shared headless bootstrap, a dedicated `OmniClipRAG-MCP.exe` shell, and the two V1 read-only tools `omniclip.status` plus `omniclip.search`.
- Added [MCP_SETUP.md](MCP_SETUP.md) and client example configs under `examples/mcp/` for Claude Desktop, Cursor, and Cline-style MCP integrations.
- Added plain-language MCP onboarding in both READMEs, including a tested Jan.ai `stdio` setup example and natural-language prompt examples for AI-side use.
- Added [RELEASE_NOTES_v0.4.0](releases/RELEASE_NOTES_v0.4.0.md) and the persistent in-repo execution record [OmniClip RAG MCP接入实施计划](plans/OmniClip%20RAG%20MCP接入实施计划.md).

### Changed

- Changed the product from a single-shell desktop app into a dual-shell architecture: `OmniClipRAG.exe` remains the windowed GUI while `OmniClipRAG-MCP.exe` becomes the console/headless stdio MCP server over the same retrieval core.
- Changed shared startup so GUI and MCP now align on one bootstrap path for RuntimeContext, DataPaths, QueryService initialization, and packaged Runtime discovery.
- Changed query execution so the MCP route can reuse the existing broker/query core without exporting context packs, keeping MCP effectively read-only.
- Changed the visible app/package metadata to `v0.4.0`.

### Fixed

- Fixed the architectural risk of trying to hang stdio MCP off the windowed GUI executable by introducing a separate headless packaging target instead of overloading the desktop EXE.
- Fixed MCP query transparency by making degraded lexical fallback explicit through `effective_mode`, `degraded`, and `warnings` rather than silently pretending full semantic retrieval is always active.
- Fixed read/write side effects for headless tool calls by allowing query execution without automatic export-file generation.

## V0.3.3 - 2026-03-17

### Added

- Added [RELEASE_NOTES_v0.3.3](releases/RELEASE_NOTES_v0.3.3.md) for the Tika compatibility-first indexing and installer-progress release.
- Added an in-repo execution record [Tika建库稳定性与安装进度闭环计划](plans/Tika建库稳定性与安装进度闭环计划.md) so this Tika stabilization work can be resumed without chat history.
- Added inline Tika runtime installation progress in the Qt configuration page, including visible stage, current item, byte progress, and install target.

### Changed

- Changed Tika parsing from an XHTML-only contract to a compatibility-first chain of `text/plain -> rmeta/json`, so valid Tika-supported files no longer depend on one fragile response surface.
- Changed Tika normalization so extension indexing now succeeds whenever extractable body text is available, instead of treating missing XHTML as a hard failure.
- Changed README / README.zh-CN to `v0.3.3`, renamed the capability section to `Core Features / 核心特性`, and added an explicit open-source acknowledgements section before the license block.

### Fixed

- Fixed the Tika build regression where matched EPUB / DOCX files could all end up as "skipped" because the old `Accept: application/xhtml+xml` request path returned `HTTP 406` against Tika 3.2.3.
- Fixed Tika build reporting so expected skips (for example zero-byte files) are now separated from real parse failures, with recent issue summaries surfaced back to the UI.
- Fixed the Tika Runtime auto-install UX black box by wiring backend progress events into the page instead of leaving users with only start/end feedback.

## V0.3.2 - 2026-03-17

### Added

- Added a bundled Tika suffix catalog fallback so the `Select Tika formats` dialog can expose a much larger format set even before any local Tika JAR is installed.
- Added explicit active-vs-preferred Runtime path surfacing in the Qt Runtime page, making it clear which runtime is currently in use and where future repairs/downloads will be installed.
- Added [RELEASE_NOTES_v0.3.2](releases/RELEASE_NOTES_v0.3.2.md) for the cross-version Runtime stabilization and Tika catalog completion release.
- Added the in-repo execution record [Runtime跨版本稳定化与Tika全量格式闭环计划](plans/Runtime跨版本稳定化与Tika全量格式闭环计划.md) so this packaging/runtime/Tika closure work can be resumed without chat history.

### Changed

- Changed the packaged Runtime install target so frozen builds now default to the shared AppData runtime root under `%APPDATA%\\OmniClip RAG\\shared\\runtime` instead of writing only to the current EXE folder.
- Changed Runtime discovery so packaged builds can reuse valid legacy runtimes from the current version folder, a moved runtime folder, or sibling `OmniClipRAG-v*/runtime` directories before asking users to download again.
- Changed `_runtime_components.json` handling so new installs prefer relocatable relative paths while old absolute-path manifests remain backward compatible.
- Changed Tika catalog construction to use a strict fallback chain of `installed jar -> bundled suffix list -> curated defaults`, while continuing to exclude PDF from the Tika picker.
- Changed the visible app/package version metadata to `v0.3.2`.

### Fixed

- Fixed the cross-version Runtime breakage where moving `v0.3.0/runtime` into a newer packaged folder could still make healthy components appear missing because of stale absolute registry paths.
- Fixed component discovery for versioned Runtime payload directories such as `components/semantic-core-<timestamp>`, so the newest valid payload is discovered automatically.
- Fixed the Tika format picker regression where users without a locally installed Tika JAR still saw only the old tiny curated list instead of the larger catalog.
- Fixed the packaged build closure so the Tika fallback resource is bundled into the app, while Runtime payloads, Tika JARs, and JRE assets still stay outside the EXE package.

## V0.3.0 - 2026-03-16

### Added

- Added the isolated extension-format subsystem under `omniclip_rag/extensions/`, including dedicated PDF parsing/indexing, Tika runtime management, white-listed Tika format selection, independent watch state, and cross-source query broker support.
- Added a componentized Runtime management flow with a dedicated Qt page, per-component repair/cleanup, pending-update staging, and official-vs-mirror manual/automatic install guidance.
- Added a packaged self-check query path plus the Markdown query/runtime RCA planning and trace infrastructure, so query diagnosis can be resumed from repo docs instead of conversation history.
- Added [RELEASE_NOTES_v0.3.0](releases/RELEASE_NOTES_v0.3.0.md) for this source-only extension/runtime milestone release.

### Changed

- Changed the desktop app to a Qt-only shell by removing the legacy Tk UI path from the repository and keeping future fixes focused on one real desktop implementation.
- Changed the packaged launcher/runtime bootstrap chain to handle pending runtime updates, startup/runtime diagnostics, and packaged-vs-development behavior more explicitly.
- Changed Runtime UX from one opaque repair block into component-oriented management that separates semantic core, vector storage support, and optional NVIDIA/CUDA acceleration.
- Changed Markdown query diagnostics so capability logs, execution-path traces, and packaged self-check evidence can be compared against real GUI behavior during RCA.

### Fixed

- Fixed multiple runtime repair drift issues around pending-vs-live application, script-version mismatch, PowerShell compatibility, and stale health checks that previously made successful repairs still look broken.
- Fixed packaged startup regressions related to launcher bootstrap, Qt runtime loading, and startup sequencing so the EXE can surface earlier, safer startup behavior.
- Fixed several GUI/query synchronization issues around live config snapshots, runtime status surfacing, and source-filter/query-path plumbing while the Markdown main-query RCA remains in progress.

## V0.2.4 - 2026-03-14

### Added

- Added a dedicated leftmost result-index column in the Qt query results table so each hit now shows its visible sequence number during review.
- Added [RELEASE_NOTES_v0.2.4](releases/RELEASE_NOTES_v0.2.4.md) for the query-workspace readability release.

### Changed

- Changed the Qt query toolbar to remove `Search and copy` plus `Copy current context`, leaving `Search` as the single primary action in the top input row.
- Changed result-table column sizing so the new sequence column fits without collapsing the main page, reason, anchor, and score columns too aggressively.
- Changed the idle query-status copy so it now points only at the remaining visible top-row action.

### Fixed

- Fixed the lack of row-level counting in `Results & Details`, which previously made it harder to tell which hit you were currently reading in a longer result list.

## V0.2.3 - 2026-03-13

### Added

- Added a dedicated copyable manual-download dialog for missing `BAAI/bge-m3`, including the target folder, Hugging Face CLI bootstrap command, official source link, mirror link, and ready-to-run Windows terminal commands.
- Added a shared `model_download_guidance_context()` helper so Qt, Tk, and future entry points reuse the same AppData-aware model-path and manual-command generation logic.
- Added [RELEASE_NOTES_v0.2.3](releases/RELEASE_NOTES_v0.2.3.md) for the model-download usability and documentation refresh release.

### Changed

- Changed the model-missing flow so clicking `Download BAAI/bge-m3 model` now explicitly splits into automatic download versus manual download guidance instead of falling back to a weak plain-text hint.
- Changed the legacy Tk manual-download path to copy the full instruction block to the clipboard before showing the dialog, compensating for old message-box text-selection limits.
- Changed README positioning and captured the future extension-format isolation plan in repo docs so the next subsystem can be resumed without losing architectural intent.

### Fixed

- Fixed missing-model guidance so manual users now get executable commands with the correct target folder created in advance, instead of only getting generic web links.

## V0.2.2 - 2026-03-13

### Added

- Added compact rebuild-state persistence that stores durable cursors and manifest signatures instead of giant per-file path payloads.
- Added large-vault rebuild watchdog diagnostics that emit structured reports when forward progress stalls for too long.
- Added safe-startup recovery tracking so the next launch can clear process-level vector resources after RAM/VRAM incidents or dirty exits.
- Added [RELEASE_NOTES_v0.2.2](releases/RELEASE_NOTES_v0.2.2.md) for the large-vault durability and versioned-release build update.

### Changed

- Changed the visible app/release version to `v0.2.2` across the packaged UI, Python package metadata, and release documentation.
- Changed rendering and query hydration to prefer lazy block/chunk lookup paths instead of eagerly materializing full lookup maps from SQLite.
- Changed packaged Windows builds to land in versioned folders such as `dist/OmniClipRAG-v0.2.2/`, preserving any existing `runtime/` inside that version folder and leaving older version folders untouched.
- Changed the packaged executable name from `launcher.exe` to `OmniClipRAG.exe`, aligning the EXE, release asset, runtime instructions, and Windows process name with the product name.

### Fixed

- Fixed rebuild-resume durability so vector continuation now trims a small suffix before replay, reducing dirty tails after crashes, power loss, or forced termination.
- Fixed large-vault render refreshes that previously needed whole-database block lookup tables in memory before rebuilding visible chunks.
- Fixed post-memory-pressure packaged startup so a dirty runtime incident is less likely to poison the next launch until the machine is rebooted.

## V0.2.1 - 2026-03-12

### Added

- Added rolling file logging with configurable size limits plus in-app open/clear controls under the data settings flow.
- Added clearer device/runtime status surfacing in the Configure page, including GPU presence, CUDA readiness, runtime completeness, CPU fallback availability, and the current effective mode.
- Added vector-stage recovery and backpressure messaging so large packaged rebuilds can explain when they are flushing, shrinking, or waiting under resource pressure.
- Added [RELEASE_NOTES_v0.2.1](releases/RELEASE_NOTES_v0.2.1.md) for the post-Qt stabilization, runtime-clarity, and large-vault hardening release.

### Changed

- Changed the visible app/release version to `v0.2.1` across the packaged UI, Python package metadata, and release documentation.
- Changed model bootstrap behavior so it focuses on the selected embedding model itself instead of incorrectly piggybacking on CUDA/runtime guidance.
- Changed rebuild progress presentation to keep one truthful overall percentage while vector details separately report encoded, written, flushing, and recovery states.
- Changed resource-pressure handling during vector rebuilds so the pipeline proactively shrinks and yields under RAM/VRAM contention instead of waiting for late catastrophic pressure.

### Fixed

- Fixed the reranker toggle contract so disabling the optional reranker actually prevents reranker execution in the service layer.
- Fixed late runtime-guidance surprises by moving vector-runtime preflight checks earlier for rebuild, watch, query, and warmup entry points.
- Fixed writer-side vector tail handling so memory-pressure retries use smaller write batches without dropping staged rows before a successful write.
- Fixed packaged large-vault rebuild visibility so recovery periods no longer look like silent hangs when rebuild progress temporarily stalls under heavy resource pressure.

## V0.2.0 - 2026-03-11

### Added

- Added a rebuilt Qt desktop shell that now owns the packaged app flow, with a persistent `简体中文 / English` language selector in the top bar and full-window language switching.
- Added a structured CUDA/runtime guidance dialog with copyable status, install steps, and runtime completeness checks instead of relying on a plain message box.
- Added an independent hot-watch hardware-peak control plus a clickable preflight-success shortcut that jumps straight to the query activity log.
- Added [RELEASE_NOTES_v0.2.0](releases/RELEASE_NOTES_v0.2.0.md) for the Qt rewrite, state-hardening, and lean-release milestone.

### Changed

- Changed the desktop workflow so `Query` and `Configure` now form one cohesive Qt shell with persisted theme/scale preferences, refined settings copy, and clearer runtime guidance.
- Changed rebuild/watch progress feedback to use finer-grained backend updates, truthful remaining-time language, and clearer vector-tail progress reporting.
- Changed the Windows packaging flow back to the historical lean layout under `dist/OmniClipRAG/`, while still preserving any existing local `dist/OmniClipRAG/runtime/` folder across rebuilds.
- Changed the CUDA device label shown in UI copy to `CUDA(N卡GPU)` while keeping the persisted internal config value stable as `cuda`.

### Fixed

- Fixed index-state pollution so missing or cancelled rebuilds no longer reappear after restart as if a usable index already existed.
- Fixed hot-watch enable/disable behavior so watch start is blocked honestly when the index is missing or pending, stop signals close the state loop correctly, and blocked starts surface explicit feedback.
- Fixed large-vault rebuild crashes at the final vector-write tail by bounding late LanceDB write batches and releasing RAM/VRAM pressure before the final drain.
- Fixed the Qt preflight-success jump, runtime-status refresh chain, and immediate bilingual text refresh so the visible shell now stays aligned with the real backend/app state.


## V0.1.11 - 2026-03-11

### Added

- Added a page-level `Page Sort` toggle in the results table so users can regroup hits by note and order notes by average fragment score, with one-click restore back to fragment order.
- Added a dedicated query-status banner on the query page that clearly shows idle, blocked, running, and completed states with stage-aware progress feedback.
- Added a `UI` settings page with persisted text scaling plus `Light / Dark / Follow system` theme controls.

### Changed

- Changed quick-start and advanced-option toggles to local show/hide behavior instead of rebuilding the whole desktop window for small visibility changes.
- Changed high-frequency `Configure`-driven layout work so wrap recalculation, scroll-region sync, and canvas width updates are now coalesced through deferred UI callbacks during pane dragging.
- Changed text panels, sensitive-filter editing, and query-status surfaces to follow the active theme and scaled UI typography more consistently.
- Changed the packaged Windows release flow so the local `dist/OmniClipRAG/runtime/` folder remains preserved across rebuilds, while the public release zip stays runtime-free.

### Fixed

- Fixed the most obvious GUI lag on the `Start` page and `Query` page by removing full-root rerenders from routine UI interaction paths.
- Fixed duplicate root layout tracking from piling up across rerenders, which could amplify redraw work over time.
- Fixed query-task feedback so the visible query state now reflects real backend query progress instead of leaving users unsure whether search is still running.

## V0.1.10 - 2026-03-10

### Added

- Added a dedicated `Retrieval Boost` settings area so reranker controls, AI-collaboration export, CPU / GPU batch sizing, and reranker readiness are easier to understand and adjust.
- Added explicit reranker bootstrap choices for automatic download versus manual placement, including exact cache-folder guidance and ready-state detection.
- Added compact same-parent sibling merging in full-context export so AI-facing context packs keep local structure while reducing repeated branches.

### Changed

- Changed LanceDB full rebuilds to use a bounded single-writer pipeline so encoding and vector writes can overlap without introducing aggressive multi-writer instability.
- Changed build tuning so write-queue backlog can grow write batches and slightly cool encode batches when late-stage write pressure starts dominating.
- Changed vector rebuilds so encoded vectors are materialized into rows inside the writer stage, allowing encode, row preparation, and LanceDB writes to overlap more cleanly without aggressive multi-writer risk.
- Changed the minimum relevance guidance and defaults to recommend starting around `20`, which better matches the current hybrid-score calibration.
- Changed full-context export so same-parent sibling hits can be merged into one compact fragment group, reducing repeated local branches while keeping result tables atomic.
- Changed final minimum-relevance filtering so it applies to the final displayed score after reranking, preventing low-score rows from leaking into the visible result table.

### Fixed

- Fixed reranker bootstrap so download/manual staging works even before reranking is enabled, and added explicit manual-download guidance plus duplicate-download protection.
- Fixed the `CrossEncoder(... local_files_only=...)` bootstrap error caused by passing `local_files_only` through two different argument paths.
- Fixed Windows helper subprocesses used during rebuild/runtime probing so `nvidia-smi`, `nvcc`, and clipboard commands run without flashing black console windows or stealing focus.

## V0.1.9 - 2026-03-10

### Added

- Added backend-only retrieval-shaping modules for query profiling, runtime hit selection, optional reranking, and query-limit recommendation history.
- Added optional `BAAI/bge-reranker-v2-m3` support with manual bootstrap, batching, truncation, CUDA OOM recovery, CPU fallback, and GUI settings.
- Added an optional AI collaboration export mode that appends minimal retrieval guidance without forcing a fixed tail prompt into every context pack.
- Added a build-performance controller with `30% / 50% / 90%` hardware-peak profiles, Windows CPU/GPU/memory sampling, adaptive encode/write batch sizing, and live rebuild tuning summaries in the desktop task panel.
- Added a phase-aware rebuild ETA tracker that blends static history, current-stage recent throughput, and vector tail-rate history instead of trusting one linear average.

### Changed

- Changed large-vault rendering and vector rebuild paths to stream in bounded batches instead of materializing the whole rendered/vector document set at once.
- Changed storage-layer `IN (...)` reads/deletes to honor SQLite variable limits dynamically, so huge vaults and huge single pages no longer fail near the end of indexing.
- Changed mixed retrieval to run through typed query profiles so short terms, concept terms, and natural-language queries can use different fusion and candidate-pool strategies.
- Changed same-page post-selection to novelty-based suppression instead of blunt same-page penalties, reducing duplicate evidence without discarding complementary fragments.
- Changed query-limit guidance so it is derived from persisted runtime history and reranker state, while remaining advisory rather than auto-rewriting user settings.
- Changed vector rebuild batching so CUDA encode size and LanceDB write size are tuned independently, with OOM-triggered shrink behavior and resource-aware expansion under headroom.
- Changed rebuild ETA updates so indexing, rendering, and vectorizing now use their own recent windows, and vector ETA can learn from tail-speed history written by previous runs.

### Fixed

- Fixed `sqlite3.OperationalError: too many SQL variables` during late-stage render/FTS refresh on large vaults.
- Fixed large single-page incremental updates so tens of thousands of chunks no longer build oversized vector delete/upsert batches.
- Fixed the query-limit tooltip/runtime contract so GUI hints no longer depend on local recomputation or `__dict__` access against slots dataclasses.
- Fixed reranker local-model readiness checks so a locally present cross-encoder can be used without being mistaken for a missing embedding cache.
- Fixed AI collaboration export language fallback so Chinese retrieval sessions stay Chinese even on an English system locale.

## V0.1.8 - 2026-03-09

### Added

- Added [RELEASE_NOTES_v0.1.8](releases/RELEASE_NOTES_v0.1.8.md) for the live-watch hardening release.
- Added persisted `watch_state.json` tracking for offline guard state, dirty render paths, dirty vector paths, and dirty vector chunk ids.
- Added desktop activity-log messages for vault offline, vault recovery, watch repair, and watch retry events.
- Added regression coverage for parse-first reindexing, vector-dirty repair, and offline snapshot handling.

### Changed

- Changed incremental watch refresh to parse changed files before swapping index rows, so temporary read/parse failures keep the previous index intact.
- Changed watch mode so watchdog and polling both run through the same `snapshot diff + stability window + delete confirmation` flow instead of trusting raw file events directly.
- Changed watch recovery so SQLite stays authoritative while vector writes can lag behind and repair later.
- Changed state-file writes to atomic replace with Windows-safe temporary files and retry logic.

### Fixed

- Fixed the risk of temporarily locked or half-written Markdown files wiping still-valid indexed content during hot updates.
- Fixed vault drop/offline scenarios so an encrypted drive disappearing is no longer interpreted as mass deletion.
- Fixed watch crash-recovery gaps by replaying dirty render/vector work from persisted workspace state.

## V0.1.7 - 2026-03-09

### Added

- Added [RELEASE_NOTES_v0.1.7](releases/RELEASE_NOTES_v0.1.7.md) for the chunk-first retrieval and desktop workflow refresh.
- Added source-faithful context export that groups results by note title and emits numbered Markdown snippets instead of whole-page dumps.
- Added configurable page-title regex filtering, sensitive-content redaction controls, per-panel text search, and page-jump statistics for full-context review.
- Added rebuild confirmation when an existing index is already present.

### Changed

- Changed hybrid retrieval so lexical candidates and vector-only candidates are merged before final scoring instead of letting lexical rows suppress semantic-only recall.
- Changed the visible relevance score into a better-calibrated `0-100` engineering score that reflects lexical hits, FTS, LIKE, vector similarity, and anti-noise penalties.
- Changed the desktop shell to a two-tab `Query / Config` layout with sortable result columns, stronger layout persistence, and tighter header/config spacing.
- Changed single-character query handling so one-character searches stay lexical-only by default.
- Changed full-context export labels from `笔记片段A/B/...` to numbered fragments.

### Fixed

- Fixed whole-page fallback for list-heavy Markdown files so outline notes are exported as focused evidence blocks instead of noisy page dumps.
- Fixed Logseq block refs and embeds so UUIDs are resolved back to readable text in previews and exported context.
- Fixed exported context leakage risk by masking high-risk secrets and keeping user data out of the repository/program directory.
- Fixed responsive helper-text wrapping so the top green guidance text no longer oscillates while the window resizes.

## V0.1.6 - 2026-03-08

### Added

- Added [RELEASE_NOTES_v0.1.6](releases/RELEASE_NOTES_v0.1.6.md) for the packaged-runtime bootstrap update.
- Added runtime bootstrap metadata so packaged builds can recover the external Python standard-library and DLL search paths needed by an installed `runtime/` folder.

### Changed

- Changed the Windows runtime installer to install `torch`, `sentence-transformers`, and the pinned support packages in a single pip resolution pass.
- Changed build packaging so local `dist/OmniClipRAG/runtime/` content is preserved across rebuilds instead of being deleted.
- Changed `.gitignore` so standalone `runtime/` folders stay untracked together with the existing build-output ignores.

### Fixed

- Fixed packaged runtime installation on Windows PowerShell by rewriting `InstallRuntime.ps1` as an ASCII-safe script.
- Fixed the CUDA runtime path so the installer no longer replaces a just-installed CUDA `torch` build with the CPU build during the second dependency step.
- Fixed packaged startup bootstrap so external runtime installs can be discovered before the app decides that `torch` or `sentence-transformers` are missing.

## V0.1.5 - 2026-03-08

### Added

- Synchronized the Chinese and English README files so both documents now describe the same workflow, product scope, data layout, and caution boundaries.

### Changed

- Improved the packaged-runtime guidance so CPU users are told to install the `cpu` profile instead of being nudged toward `disabled`.
- Reworked the runtime-missing dialog into a shorter action-oriented layout with direct commands, folder scope, and size estimates.

### Fixed

- Fixed the desktop task error path so `RuntimeDependencyError` now reaches the GUI as a friendly message instead of a traceback wall in the activity log.

## V0.1.4 - 2026-03-08

### Added

- Added [RELEASE_NOTES_v0.1.4](releases/RELEASE_NOTES_v0.1.4.md) for the runtime-messaging hotfix.

### Fixed

- Fixed the runtime-missing error path so packaged builds now raise a clear `RuntimeDependencyError` instead of crashing with `NameError: _runtime_dependency_message is not defined`.
- Fixed the device summary so a machine with NVIDIA + CUDA toolkit no longer looks “mysteriously broken”; the UI now tells the user that the lean app package still needs its own runtime install.

## V0.1.3 - 2026-03-08

### Added

- Added [RELEASE_NOTES_v0.1.3](releases/RELEASE_NOTES_v0.1.3.md) for the Windows packaging hotfix.

### Fixed

- Fixed the packaged Windows EXE by copying `pyarrow.libs` into the final onedir build, so `pyarrow` no longer fails during desktop startup.
- Fixed the published Windows release asset so the lightweight package stays small without shipping a broken `lancedb` / `pyarrow` startup path.

## V0.1.2 - 2026-03-08

### Added

- Added workspace-level build-history timing so later prechecks and rebuild ETAs can learn from real local runs.
- Added explicit cancel handling for full rebuilds alongside the existing pause / resume flow.
- Added the new Chinese product name **方寸引** across the desktop title and Chinese-facing documentation.
- Added [RELEASE_NOTES_v0.1.2](releases/RELEASE_NOTES_v0.1.2.md) for the runtime and naming update.
- Added [RUNTIME_SETUP.md](RUNTIME_SETUP.md) and a packaged `InstallRuntime.ps1` flow for lean Windows releases.

### Changed

- Changed the default device policy from fixed `cpu` to `auto`, so the app can use CUDA automatically when the active runtime truly supports it.
- Changed the Chinese-facing product name from `无界 RAG` to `方寸引`.
- Changed the precheck and rebuild ETA pipeline to blend static expectations, live progress, and recent workspace history.
- Changed the public README files so they match the current product positioning, acceleration behavior, data-layout model, and lean-release packaging strategy.

### Fixed

- Fixed the vector rebuild path so pause / resume and live ETA use the real interruptible batching implementation instead of an older coarse-grained loop.
- Fixed Windows release bloat by removing very large optional AI runtimes from the main packaged app and moving them to a separate runtime-install flow.
- Fixed clipboard export failures on Chinese Windows by bypassing `gbk` console encoding when writing context packs to `clip`.
- Fixed paused rebuild timing so elapsed time no longer keeps drifting while work is suspended.
- Fixed the last remaining test and UI naming references that still pointed at the old Chinese product name.

## V0.1.1 - 2026-03-08

### Added

- Added multi-vault switching with isolated per-vault workspaces.
- Added explicit separation between shared cross-vault data and vault-specific workspace data.
- Added auto-download / manual-download model selection with `hf-mirror.com` and Hugging Face fallback guidance.
- Added space-and-time prechecks that estimate both disk usage and first-run duration.
- Added persisted unfinished-build state, restart-time resume prompts, and real pause/resume for full rebuilds.
- Added live task progress, elapsed-time, and ETA feedback to the desktop task panel.
- Added workspace-level build-history timing so later prechecks and rebuild ETAs can learn from real local runs.
- Added regression tests for paused rebuild control in the service layer, vector layer, and GUI layer.
- Added cancel support for full rebuilds so users can stop an in-flight rebuild without leaving an unhandled task failure.
- Added score-threshold filtering and per-hit include toggles so users can curate the final context pack before copying.
- Added runtime device capability reporting for `auto` / `cpu` / `cuda` selection in the desktop settings panel.
- Added [RELEASE_NOTES_v0.1.1](releases/RELEASE_NOTES_v0.1.1.md) for the post-`v0.1.0` desktop hardening update.

### Changed

- Reworked the desktop app into a more newcomer-first bilingual workflow with clearer guidance and fuller runtime localization.
- Changed data layout so model cache and general logs live under `shared/`, while each vault keeps its own isolated workspace under `workspaces/<workspace-id>/`.
- Changed the preflight flow to explain both storage cost and estimated build/download time before heavy operations begin.
- Changed model setup prompts so users can choose automatic download or manual download instructions before the app starts pulling files.
- Changed model loading so a valid local model cache is treated as authoritative and is reused across query, rebuild, and bootstrap flows.
- Changed full rebuild execution to support interruption recovery, batch-based vector writes, and explicit desktop-side pause/resume control.
- Changed desktop task feedback so users see task state, elapsed time, ETA, and rebuild progress instead of waiting silently.
- Changed the default device policy from fixed `cpu` to `auto`, so the runtime can use CUDA when it is genuinely available and otherwise fall back safely.
- Changed the quick-start area into a collapsible newcomer guide so the first screen stays compact while preserving onboarding help.
- Changed query presentation to show explicit hit reasons, focused excerpts, and a 0-100 relevance scale that maps to the visible score filter.
- Changed build packaging hygiene so only the formal `dist/OmniClipRAG/` delivery folder is kept after validation.

### Fixed

- Fixed unnecessary Hugging Face network calls during search or indexing when a complete local model cache already exists.
- Fixed rebuild failures caused by unreadable Markdown files by skipping unreadable files instead of aborting the whole run.
- Fixed rebuild crashes caused by duplicated Logseq `id:: UUID` values by demoting later duplicates instead of breaking SQLite insertion.
- Fixed stale or invalid split-pane state that could collapse parts of the desktop layout after launch.
- Fixed first-run friction where startup background work could collide with a user's first button click.
- Fixed repeated model-download prompting when the model was already present and passed local integrity checks.
- Fixed rebuild progress plumbing so the vector stage actually uses the interruptible batch path that pause / resume and live ETA depend on.
- Fixed clipboard export failures on Chinese Windows by bypassing `gbk` console encoding when writing context packs to `clip`.
- Fixed paused rebuild timing so elapsed time and ETA no longer keep drifting while work is suspended.
- Fixed query-result usability by preventing the context pack from blindly copying every returned hit unless the user keeps it selected.

## V0.1.0 - 2026-03-07

### Added

- Delivered the first desktop GUI workflow for configuration, preflight, model bootstrap, rebuild, query, hot watch, open-directory actions, and selective cleanup.
- Added dual parsing support for standard Markdown and Logseq-style Markdown.
- Added support for page properties, block properties, `id:: UUID`, block refs `((uuid))`, and block embeds `{{embed ((uuid))}}`.
- Added a `SQLite + FTS5` metadata and lexical retrieval layer.
- Added a `LanceDB + bge-m3` vector retrieval path.
- Added preflight disk estimation and persisted preflight history.
- Added `scripts/run_gui.ps1` as the desktop development entry point.
- Added `omniclip_rag/formatting.py` for shared formatting logic.
- Added `README.zh-CN.md` as the secondary Chinese-facing documentation.
- Added bilingual desktop language switching, hover tooltips, and explicit newcomer-first quick-start guidance.
- Added a generated flat app icon for the desktop window, taskbar, and packaged EXE.

### Changed

- Switched the primary product surface from CLI-first to desktop GUI-first.
- Updated the EXE build to target a windowed desktop application.
- Extended cleanup support to include exported context packs.
- Tightened `.gitignore` to exclude local user data, build outputs, caches, and the local sample vault.
- Reworked public-facing documentation to an English-primary structure.
- Reworked the desktop layout into a clearer flat UI with a smaller header, lighter palette, more obvious first-run actions, and tabbed left-side workspace sections.

### Fixed

- Fixed vector storage not being cleared together with the SQLite index.
- Fixed false-positive local model readiness when cache directories were incomplete.
- Fixed Windows console / EXE output encoding issues.
- Fixed Tk font parsing issues that could block GUI startup on Windows.
- Fixed blurry desktop rendering by enabling Windows DPI awareness and updating the GUI font baseline.
- Fixed EXE packaging so icon resources are bundled and the executable embeds the product icon.

### Notes

- The current stable default remains `torch + bge-m3`.
- ONNX remains a future optimization path, not the default production route for `V0.1.0`.
- CLI remains available for debugging and automation, but GUI is now the primary workflow.
