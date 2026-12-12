<div align="center">

<img src="docs/assets/social-preview.jpg" alt="Caelune——私人知识，本地检索" width="900" />

# Caelune（凯露恩）

**面向 Windows 的本地优先知识检索工具与只读 MCP Server，用来搜索私有 Markdown、PDF 和 Tika 扩展资料库。**

[![最新版本](https://img.shields.io/github/v/release/EllisMorrow/Caelune?style=flat-square&label=release&color=0b7285)](https://github.com/EllisMorrow/Caelune/releases/latest)
[![Windows](https://img.shields.io/badge/platform-Windows-15584f?style=flat-square)](https://github.com/EllisMorrow/Caelune/releases/latest)
[![本地优先](https://img.shields.io/badge/local--first-yes-1d7467?style=flat-square)](#隐私边界)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-listed-1f6feb?style=flat-square)](https://registry.modelcontextprotocol.io/v0/servers?search=io.github.EllisMorrow/caelune-mcp)
[![下载量](https://img.shields.io/github/downloads/EllisMorrow/Caelune/total?label=downloads&color=5c677d&style=flat-square)](https://github.com/EllisMorrow/Caelune/releases)
[![许可证](https://img.shields.io/badge/license-MIT-2f7d32?style=flat-square)](LICENSE)

[下载 Windows 版](https://github.com/EllisMorrow/Caelune/releases/latest) ·
[English README](README.md) ·
[官方网站](https://ellismorrow.github.io/Caelune/?lang=zh) ·
[使用 Wiki](https://github.com/EllisMorrow/Caelune/wiki) ·
[MCP 接入说明](MCP_SETUP.md)

</div>

## 凯露恩能做什么

凯露恩会在你的电脑上为现有知识资料建立本地索引，把精确文字检索、结构信号、语义向量检索、可选重排和来源明确的上下文组装结合起来。

桌面版负责管理数据目录、Runtime、模型、知识库建库、热监听、查询和结果查看。可选的 MCP Server 则通过两个只读工具，把同一套检索能力提供给支持 MCP 的 AI 客户端。

<div align="center">
  <img src="docs/assets/caelune-local-search-flow.webp" alt="凯露恩从本地私人文档中检索并排序带来源的结果，用户可直接查看，也可选择性提供给 AI" width="900" />
  <br />
  <sub>在本地查询 Markdown、PDF 和其他文档，直接查看带来源的结果，或将选定证据提供给 AI。</sub>
</div>

### 按目标选择入口

| 我想要…… | 从这里开始 |
| --- | --- |
| 安装 Windows 版并完成第一次建库 | [快速开始](https://github.com/EllisMorrow/Caelune/wiki/Getting-Started) |
| 了解 Runtime、模型、CPU、CUDA 或资源提示 | [Runtime 与模型](https://github.com/EllisMorrow/Caelune/wiki/Runtime-and-Models) |
| 让笔记修改后自动进入索引 | [知识库与热监听](https://github.com/EllisMorrow/Caelune/wiki/Knowledge-Bases-and-Live-Watch) |
| 通过 MCP 连接 AI 客户端 | [MCP 接入](https://github.com/EllisMorrow/Caelune/wiki/MCP-Integration) |
| 安全排查故障 | [故障排查](https://github.com/EllisMorrow/Caelune/wiki/Troubleshooting) |

### 可选的 ONNX 加速（v0.7.0）

Windows x64 上，已有 NVIDIA CUDA 的用户建议继续使用 **torch + Auto**。AMD、Intel 等 DirectX 12 显卡可尝试 **onnx + Auto**。实际支持取决于驱动、可用内存和模型。仅检测到显卡不代表模型能够加速。

向量建库和查询会检查可用内存、Windows 提交余量和可读取的显存预算。任一余量低于 1 GiB 时会提示并限制批次。显存紧张时优先尝试显卡，共享内存由 Windows 和驱动管理。可用内存或提交余量低于 512 MiB 时，支持取消的向量建库会等待并自动复查，查询阶段则短暂等待，必要时保留基础检索结果。资源恢复后建库逐步提速。此机制不改变模型精度，也不能保证在内存不足以加载模型时完成任务。

1. 到「配置 → 运行组件」安装「索引与存储支撑」，按提示重启。默认 BGE-M3 的 ONNX 推理无需安装 Torch 语义核心。
2. 在「索引与性能」选择 onnx 和 Auto，保存，在「知识库」下载 BAAI/bge-m3。首次约 2.28 GB。Torch 版约 2.29 GB。切换时保留旧权重，只补缺失文件。
3. 选择「安装 / 验证显卡加速（DirectML）」，或只使用 CPU 时选「准备 ONNX 基础组件」。如缺失，分词器约 3 MB，DirectML 约 25 MB。验证会在独立进程比较 CPU 和 GPU 的结果，检查实际 GPU 执行。Auto 可回退到 CPU。验证通过后也可选「GPU · DirectML」固定显卡，此时不自动改用 CPU 重试，重排需准备对应 ONNX 模型。切换向量运行时后保存、重启并重建对应索引。
4. 可选重排采用 [BGE 重排模型的社区 ONNX 导出](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX)。在「检索增强」选择 FP32（约 2.29 GB）或 FP16（约 1.15 GB）。自动选择优先复用已安装版本。首次使用 CPU 或已验证的专用显存至少 8 GiB 时优先 FP32，其余优先 FP16。这是估算，不能保证剩余显存足够。更换重排精度不需重建索引。Auto 或 CPU 模式下，尚未下载目标版本时可沿用已有 Torch 重排。自定义模型不保证支持 DirectML。

自动下载可选官方源或镜像。内置模型、运行组件和 Tika/Java 的镜像模式会依次尝试多个候选地址，失败再尝试官方渠道。部分备用地址共享同一上游。第三方镜像可见 IP 和请求的公开文件名。内置文件下载后校验，再安装。下载量为成功传输的文件估算，重试和解压临时文件会增加流量和占用。

## 界面预览
以下为 v0.6.0 界面，使用虚构笔记演示。从查询台搜索，在卡片中筛选命中结果，再用目录跳转到要阅读的上下文。
查询台集中放置问题输入、检索范围、查询设置与实时阶段状态；“结果与详情”使用独立页面展示带来源标签的命中结果、片段详情、完整上下文选择和页面过滤。

<div align="center">
  <a href="docs/assets/readme-query-console-zh-CN.png">
    <img src="docs/assets/readme-query-console-zh-CN.png" alt="凯露恩查询台界面" width="100%" />
  </a>
  <br />
  <sub>查询台 · 点击图片可查看原始尺寸</sub>
</div>

<br />

<div align="center">
  <a href="docs/assets/readme-results-details-zh-CN.png">
    <img src="docs/assets/readme-results-details-zh-CN.png" alt="凯露恩结果与详情界面" width="100%" />
  </a>
  <br />
  <sub>结果与详情 · 点击图片可查看原始尺寸</sub>
</div>

## 下载

进入[最新版本 Releases](https://github.com/EllisMorrow/Caelune/releases/latest)，根据用途选择文件：

| 文件标识 | 用途 |
| --- | --- |
| `WIN-EXE` | 普通 Windows 桌面使用：配置、建库、热监听、查询和查看结果 |
| `MCP-...-win64.zip` | 手动配置本地 `stdio` MCP 客户端 |
| `.mcpb` | MCP Registry 或支持 MCPB 的客户端 |

> [!IMPORTANT]
> MCP 包不会建立或修改知识库。第一次使用必须先通过 Windows 桌面版完成建库。

## 核心能力

v0.6.0 桌面版加入可选本地查询历史、表格与卡片视图、阅读目录和可选更新检查。顶部下载徽章以 GitHub 实际发布版本为准。

- **本地优先存储**：索引、配置、模型、日志和 Runtime 都保存在当前启用的本地数据目录中。
- **理解 Markdown 与 Logseq**：除普通 Markdown 外，也处理常见的 Logseq 页面属性、块属性、块引用和嵌入。
- **混合检索**：结合 SQLite FTS5、结构评分、LanceDB 向量检索、`BAAI/bge-m3` 和可选的 `BAAI/bge-reranker-v2-m3`。
- **PDF 与 Tika 扩展资料库**：扩展格式使用独立索引，再以明确来源标签合并展示。Tika 目录会暴露1,290种格式条目，实际兼容性仍取决于文件内容和解析器。
  升级到 v0.5.12 后，在桌面端运行一次「扩展格式 → 变动更新」，即可刷新已入库网页的索引，过滤网页样式、脚本等杂项。停止任务时，界面会分别显示「正在停止」和「已停止」。
- **事件驱动热监听**：只响应真实文件变化，等待可配置的安静时间后再进行增量更新，并使用一次性子进程释放资源。
- **查询阶段可见**：准备、字面召回、语义召回、融合、重排、结果整理和上下文组装都会显示在查询台。
- **根据资源自动执行**：Auto 可使用 CUDA 或已验证的 DirectML，程序会根据可用资源调整批次。
- **沙箱隔离与安全防护**：PDF 预检和解析运行在受内存限制的独立子进程中；Tika/JRE 组件校验哈希并仅在 `127.0.0.1` 校验对端 PID 后传输数据；扫描阶段拦截越界符号链接。
- **只读 MCP 接口**：AI 客户端可以查看状态和查询，但不能建库、删除数据或修改配置。

## 隐私边界

凯露恩是“本地优先”软件，但不对所有可能的使用方式作绝对离线承诺。

- 建库时只读取来源文件；正常建库和移除来源操作不会删除或改写原始笔记和文档。
- 下载 Runtime、模型、Java 或 Tika 等组件需要网络。
- **自动检查更新默认关闭。** 在「配置 → 外观与阅读」可手动检查或开启自动检查。开启后，程序启动约 30 秒后在后台检查，运行期间每 24 小时最多自动检查一次。有新版时，点击配置页顶部提示进入 [GitHub Releases](https://github.com/EllisMorrow/Caelune/releases/latest) 自行下载，程序不会自动安装。
- v0.7.0 的自动与手动检查均访问 GitHub 最新发布接口。仅自动检查会额外请求对应版本的 `latest.json`，通过本地标记限制同一 Windows 系统的所有账户对每个版本合计最多尝试一次，失败也不重复请求。标记是 `%ProgramData%\Caelune\release-checks` 下以版本号命名的空文件。无法创建时仅检查版本，不请求清单。删除标记或重装系统可能重复计数。已发布的 v0.6.0 仍可能每天请求该文件。检查不会发送笔记、查询内容、本地路径或唯一设备标识。GitHub 及其下载服务会收到 IP 地址、请求时间、通用客户端名称等常规网络信息。该文件的下载次数可用于观察检查量趋势，包含重复请求或自动化下载，无法统计去重用户数。
- 检索内容只有在你复制、导出，或者明确允许 MCP 客户端查询时才会离开软件界面。
- 发送给第三方 AI 的内容仍受对应服务自身隐私政策约束。

请为重要资料保留备份，并在高风险场景中核对检索内容。

## 快速开始

1. 下载文件名中带有 `WIN-EXE` 的发行包。
2. 解压后运行 `Caelune.exe`。
3. 等待启动时的 Runtime 自动检测完成。
4. 选择本地数据目录，并添加一个或多个 Markdown 知识库目录。
5. 根据所选运行时的提示准备相应的组件和模型。
6. 第一次执行一次全量建库。
7. 在查询台开始搜索；如果希望后续修改自动进入索引，再开启热监听。

完整步骤请看：[快速开始 Wiki](https://github.com/EllisMorrow/Caelune/wiki/Getting-Started)。

## 实际运行条件

- 64位 Windows
- 足够容纳程序、外置 Runtime、本地模型和索引的磁盘空间
- 第一次下载 Runtime 和模型时需要联网，除非手动准备安装文件
- 支持 CPU，显卡加速需要兼容的硬件和驱动。
- 大型知识库和本地 AI 模型建议启用 Windows 自动管理分页文件

Runtime 和模型采用外置目录，可以在多个软件版本间复用健康组件。详细说明见：[Runtime 与模型](https://github.com/EllisMorrow/Caelune/wiki/Runtime-and-Models)。

## 检索流程

```mermaid
flowchart LR
    A["Markdown / PDF / Tika 来源"] --> B["本地解析与索引"]
    B --> C["FTS5 字面召回"]
    B --> D["LanceDB 语义召回"]
    C --> E["融合与过滤"]
    D --> E
    E --> F["可选重排"]
    F --> G["结果与上下文包"]
    G --> H["剪贴板或只读 MCP"]
```

## 一分钟了解 MCP

1. 先用桌面版建立至少一个知识库。
2. 手动配置 `stdio` 时下载 MCP ZIP；支持 Registry/MCPB 时使用对应发布包。
3. 在兼容客户端（Claude Desktop、Cursor、Cline、OpenClaw 或 Jan.ai）中指向 `Caelune-MCP.exe`：

```json
{
  "mcpServers": {
    "caelune": {
      "command": "C:\\Apps\\Caelune\\Caelune-MCP.exe",
      "args": []
    }
  }
}
```

4. 客户端可以调用：
   - `omniclip.status`：查看环境是否就绪以及当前检索模式
   - `omniclip.search`：取得带来源标签的检索结果
   - `omniclip.read`：按检索返回的 `ref` 精读上下文（也可通过 `Caelune-MCP.exe cli status|query|read` 只读调用）

### 只下载了 MCP 或 CLI 时

先看工具返回的运行状态和数据目录。如果你已经用桌面版建过库，用 **CAELUNE_DATA_ROOT** 或 CLI 的 **--data-root** 指向已有数据目录。首次使用则从 [最新发行页](https://github.com/EllisMorrow/Caelune/releases/latest) 下载 Windows 桌面 ZIP，解压运行 **Caelune.exe**，选好资料目录并建库。

查书名、专有名词可以使用关键词模式。MCP 传 **query_mode: lexical-only**，CLI 用 **--mode lexical**。需要理解含义的查询可以使用默认混合模式。搜索后，MCP 的 **omniclip.read** 可通过 **refs** 一次精读最多 8 条引用，CLI 的 **cli read** 可依次传入多条引用。完整命令和故障处理见 [MCP 与 CLI 使用指南](MCP_SETUP.md#first-time-setup-or-reconnecting-an-existing-library)。

部分客户端不能直接连接本地 `stdio` Server，需要本地代理。请看 [MCP 接入 Wiki](https://github.com/EllisMorrow/Caelune/wiki/MCP-Integration) 和 [MCP_SETUP.md](MCP_SETUP.md)。

## 使用文档

### 更多 Wiki 指南

- [查询与资源管理](https://github.com/EllisMorrow/Caelune/wiki/Search-and-Resources) — 检索阶段与资源提示说明
- [PDF 与 Tika](https://github.com/EllisMorrow/Caelune/wiki/PDF-and-Tika) — 独立扩展格式索引管线
- [完整 Wiki 首页](https://github.com/EllisMorrow/Caelune/wiki) — 全部用户指南（常用入口见上方 [按目标选择入口](#按目标选择入口)）

### 项目参考

- [架构说明](ARCHITECTURE.md)
- [Runtime 技术说明](RUNTIME_SETUP.md)
- [MCP 技术说明](MCP_SETUP.md)
- [更新日志](CHANGELOG.md)
- [第三方许可与声明](THIRD_PARTY_NOTICES.md)
- [历史版本](https://github.com/EllisMorrow/Caelune/releases)

## 开发入口

```powershell
# 启动桌面 GUI
.\scripts\run_gui.ps1

# CLI 状态与查询
.\scripts\run.ps1 status
.\scripts\run.ps1 query "你的问题"

# 构建 Windows 发布包
.\scripts\build_exe.ps1

# 从源码运行 MCP 自检
python launcher_mcp.py --mcp-selfcheck
```

开发者入口和架构索引请看：[开发与架构 Wiki](https://github.com/EllisMorrow/Caelune/wiki/Development-and-Architecture)。

## 许可证与第三方软件

凯露恩采用 [MIT License](LICENSE)。项目使用了 PySide6、SQLite、LanceDB、Apache Arrow、PyTorch、sentence-transformers、Transformers、BGE 模型、PyPDF、Apache Tika、Eclipse Temurin、watchdog、PyInstaller 和 Model Context Protocol SDK 等开源项目。

仓库级许可和分发说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

> [!NOTE]
> 凯露恩及其检索结果不提供任何担保。请核对重要结果、保留资料备份，也不要把检索内容或下游 AI 输出作为医疗、法律、金融、安全关键或其他高风险决策的唯一依据。
