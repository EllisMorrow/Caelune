<div align="center">

<img src="docs/assets/social-preview.jpg" alt="Caelune — Private knowledge. Local retrieval." width="900" />

# Caelune

**A local-first Windows desktop app and read-only MCP server for searching private Markdown, PDF, and Tika-backed knowledge bases.**

[![Latest Release](https://img.shields.io/github/v/release/EllisMorrow/Caelune?style=flat-square&label=release&color=0b7285)](https://github.com/EllisMorrow/Caelune/releases/latest)
[![Windows](https://img.shields.io/badge/platform-Windows-15584f?style=flat-square)](https://github.com/EllisMorrow/Caelune/releases/latest)
[![Local-first](https://img.shields.io/badge/local--first-yes-1d7467?style=flat-square)](#privacy-boundary)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-listed-1f6feb?style=flat-square)](https://registry.modelcontextprotocol.io/v0/servers?search=io.github.EllisMorrow/caelune-mcp)
[![Downloads](https://img.shields.io/github/downloads/EllisMorrow/Caelune/total?label=downloads&color=5c677d&style=flat-square)](https://github.com/EllisMorrow/Caelune/releases)
[![License](https://img.shields.io/badge/license-MIT-2f7d32?style=flat-square)](LICENSE)

[Download Windows app](https://github.com/EllisMorrow/Caelune/releases/latest) ·
[中文说明](README.zh-CN.md) ·
[Website](https://ellismorrow.github.io/Caelune/) ·
[User Wiki](https://github.com/EllisMorrow/Caelune/wiki) ·
[MCP Setup](MCP_SETUP.md)

</div>

## What Caelune does

Caelune builds searchable indexes from knowledge you already keep on your own computer. It combines exact-text retrieval, structural signals, semantic vector search, optional reranking, and source-aware context assembly.

The desktop app manages data roots, Runtime components, models, knowledge-base builds, live watch, queries, and result review. The optional MCP server exposes the same retrieval core to MCP-capable AI clients through two read-only tools.

<div align="center">
  <img src="docs/assets/caelune-local-search-flow.webp" alt="Caelune searches private local documents, ranks source-linked results for direct review, and can optionally provide selected evidence to AI" width="900" />
  <br />
  <sub>Search local Markdown, PDF, and other documents, review source-linked results directly, or provide selected evidence to AI.</sub>
</div>

### Choose your path

| I want to… | Start here |
| --- | --- |
| Install the Windows app and build my first index | [Getting Started](https://github.com/EllisMorrow/Caelune/wiki/Getting-Started) |
| Understand Runtime, models, CPU, CUDA, or resource messages | [Runtime and Models](https://github.com/EllisMorrow/Caelune/wiki/Runtime-and-Models) |
| Keep indexes current after editing notes | [Knowledge Bases and Live Watch](https://github.com/EllisMorrow/Caelune/wiki/Knowledge-Bases-and-Live-Watch) |
| Connect an AI client through MCP | [MCP Integration](https://github.com/EllisMorrow/Caelune/wiki/MCP-Integration) |
| Diagnose a problem safely | [Troubleshooting](https://github.com/EllisMorrow/Caelune/wiki/Troubleshooting) |

### Optional ONNX acceleration in v0.7.0

On Windows x64, keep **torch + Auto** if NVIDIA CUDA works. AMD, Intel and other DirectX 12 GPUs can try **onnx + Auto**. Driver support and available memory matter. Detecting an adapter alone does not confirm acceleration.

Vector indexing and search check available RAM, Windows commit headroom and GPU budgets where available. Below 1 GiB, Caelune limits batch sizes and displays a notice. It tries the GPU first under VRAM pressure. Windows and the driver manage shared memory. Below 512 MiB of RAM or commit headroom, cancellable vector builds wait and recheck. Query stages wait briefly and may return basic results. Builds ramp back up gradually without changing model precision. The model still needs enough memory to load.

1. Install **Index & Storage** under Runtime and restart as prompted. The built-in BGE-M3 ONNX path can run without the Torch semantic core.
2. Choose onnx and Auto in Index & Performance, save, then download BAAI/bge-m3 under Libraries. The ONNX model takes about 2.28 GB and Torch about 2.29 GB. Switching keeps previous weights and downloads missing files.
3. Select **Install / verify DirectML** or **Prepare ONNX CPU**. Missing tokenizers require about 3 MB and DirectML about 25 MB. Verification compares CPU and GPU results in isolated processes and checks GPU execution. Auto permits CPU recovery. Select GPU · DirectML after verification to avoid CPU retries. Fixed GPU needs the matching ONNX reranker for optional reranking. Save, restart and rebuild the affected index when changing embedding runtimes.
4. Optional reranking uses the [community ONNX export](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX). Choose FP32 (~2.29 GB) or FP16 (~1.15 GB) in retrieval settings. Auto reuses an installed export first. For a new installation it prefers FP32 on explicit CPU or a verified adapter with at least 8 GiB dedicated memory, otherwise FP16. Free memory may vary. Precision changes do not require rebuilding the index. In Auto or CPU mode an existing Torch reranker can be reused until the requested export is installed. DirectML support is specific to the built-in models.

Choose official or mirror downloads. Mirror mode for built-in models, runtime components and Tika/Java tries multiple candidates before official channels. Some fallback URLs share an upstream. Mirrors see the IP address and public file requested. Built-in downloads are checked before installation. Estimates exclude retries and temporary extraction space.

## Interface preview
These v0.6.0 previews use fictional notes. Search from the console, then filter matches and inspect a passage before copying context.
The Query Console keeps input, scope, retrieval settings, and live query state together. Results and Details uses a separate page for source-labelled hits, snippet review, full-context selection, and page filtering.

<div align="center">
  <a href="docs/assets/readme-query-console-en.png">
    <img src="docs/assets/readme-query-console-en.png" alt="Caelune Query Console" width="100%" />
  </a>
  <br />
  <sub>Query Console · click the image to open it at full size</sub>
</div>

<br />

<div align="center">
  <a href="docs/assets/readme-results-details-en.png">
    <img src="docs/assets/readme-results-details-en.png" alt="Caelune Results and Details" width="100%" />
  </a>
  <br />
  <sub>Results and Details · click the image to open it at full size</sub>
</div>

## Download

Open the [latest release](https://github.com/EllisMorrow/Caelune/releases/latest) and choose the package that matches your use case:

| Package label | Use it for |
| --- | --- |
| `WIN-EXE` | Normal Windows desktop use: configure, build, watch, search, and review results |
| `MCP-...-win64.zip` | Manual `stdio` setup for an MCP client |
| `.mcpb` | MCP Registry or MCPB-aware clients |

> [!IMPORTANT]
> The MCP package does not build or modify knowledge bases. Build the index with the Windows desktop app first.

## Highlights

The v0.6.0 desktop build adds optional local query history, table and card views, a reading outline and optional release checks. The download badge tracks the latest published release.

- **Local-first storage** — indexes, configuration, models, logs, and Runtime payloads stay under the active local data root.
- **Markdown and Logseq awareness** — understands Markdown content plus common Logseq properties, block references, and embeds.
- **Hybrid retrieval** — combines SQLite FTS5, structure-aware scoring, LanceDB vector search, `BAAI/bge-m3`, and optional `BAAI/bge-reranker-v2-m3`.
- **PDF and Tika extensions** — maintains separate extension indexes and returns unified results with explicit source labels. The Tika catalog exposes 1,290 format entries; real compatibility still depends on the source file and parser.
  In v0.5.12, run the desktop extension incremental update once to refresh previously indexed webpages. The update extracts article text, filters common webpage noise, and clearly reports when a task is stopping or has stopped.
- **Event-driven live watch** — reacts to real file changes, waits for the configurable quiet period, and performs incremental updates in disposable worker processes.
- **Visible query stages** — preparing, lexical recall, semantic recall, fusion, reranking, finalization, and context packing remain visible in the Query Console.
- **Resource-aware execution** — Auto can use CUDA or verified DirectML. Batch size adapts to memory pressure.
- **Hardened local parsing** — runs PDF preflight and parsing in memory-capped worker subprocesses, verifies Tika/JRE checksums with `127.0.0.1` peer PID checks, and blocks out-of-root symlink escapes.
- **Read-only MCP access** — MCP clients can inspect readiness and search, but cannot build indexes, delete data, or change configuration.

## Privacy boundary

Caelune is local-first, not a promise that every possible workflow is permanently offline.

- Source files are read for indexing; normal build and source-removal operations do not delete or rewrite the original notes or documents.
- Downloads of Runtime components, models, Java or Tika use the network.
- **Update checks are off by default.** Under **Config → Appearance & reading**, check manually or enable a background check about 30 seconds after startup and at most once per 24 hours while running. A small link in Config opens [GitHub Releases](https://github.com/EllisMorrow/Caelune/releases/latest) for manual download. No automatic installation.
- In v0.7.0, both modes query GitHub’s latest release API. For automatic checks only, a local marker limits requests for each release’s version-specific `latest.json` to one attempt per Windows installation across restarts and user accounts. The marker is an empty file named after the release under `%ProgramData%\Caelune\release-checks`. If the marker cannot be created, the manifest request is skipped. A failed attempt is not repeated. Clearing markers or reinstalling Windows can repeat a count. Published v0.6.0 clients may still fetch the file daily. No notes, queries, paths or unique device IDs are sent. GitHub and its download infrastructure receive normal network metadata such as IP address, request time and a generic client name. The asset download count can indicate check volume, including repeat or automated downloads. It cannot measure unique users.
- Retrieved text leaves the app only when you copy it, export it, or explicitly let an MCP client request it.
- Third-party AI clients and anything you paste into them remain subject to their own privacy policies.

Keep backups of important source material and review retrieved context before using it in high-stakes work.

## Quick start

1. Download the release asset whose name contains `WIN-EXE`.
2. Extract the archive and launch `Caelune.exe`.
3. Wait for the automatic Runtime detection to finish.
4. Choose the local data root and add one or more Markdown knowledge-base directories.
5. Follow the runtime and model prompts for your selected backend.
6. Run a full build once.
7. Search from the Query Console. Enable live watch if you want later edits to enter the index automatically.

Detailed instructions: [Getting Started](https://github.com/EllisMorrow/Caelune/wiki/Getting-Started).

## Practical requirements

- 64-bit Windows
- Enough disk space for the application, external Runtime, local models, and indexes
- Internet access for the initial Runtime/model downloads unless the payloads are installed manually
- CPU execution is supported. GPU acceleration requires compatible drivers and hardware.
- Windows automatic paging-file management is recommended for large knowledge bases and local AI models

The Runtime and models are external sidecars so healthy components can be reused across application versions. See [Runtime and Models](https://github.com/EllisMorrow/Caelune/wiki/Runtime-and-Models).

## Retrieval flow

```mermaid
flowchart LR
    A["Markdown / PDF / Tika sources"] --> B["Local parsing and indexes"]
    B --> C["FTS5 lexical recall"]
    B --> D["LanceDB semantic recall"]
    C --> E["Fusion and filters"]
    D --> E
    E --> F["Optional reranking"]
    F --> G["Results and context pack"]
    G --> H["Clipboard or read-only MCP"]
```

## MCP in one minute

1. Build at least one knowledge base with the desktop app.
2. Download the MCP ZIP for manual `stdio` configuration, or use the Registry/MCPB package.
3. Point a compatible client (Claude Desktop, Cursor, Cline, OpenClaw, or Jan.ai) at `Caelune-MCP.exe`:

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

4. Let the client call:
   - `omniclip.status` to inspect readiness and active retrieval mode
   - `omniclip.search` to retrieve source-labelled results
   - `omniclip.read` to expand full passage context from a search `ref` (also available via `Caelune-MCP.exe cli status|query|read`)

Some clients do not accept local `stdio` servers directly and may require a local proxy. See the [MCP Integration Wiki](https://github.com/EllisMorrow/Caelune/wiki/MCP-Integration) and [MCP_SETUP.md](MCP_SETUP.md).

## Documentation

### Additional Wiki guides

- [Search and Resources](https://github.com/EllisMorrow/Caelune/wiki/Search-and-Resources) — query stages and resource messages
- [PDF and Tika](https://github.com/EllisMorrow/Caelune/wiki/PDF-and-Tika) — isolated extension pipelines
- [Full Wiki index](https://github.com/EllisMorrow/Caelune/wiki) — all user guides (see [Choose your path](#choose-your-path) above for quick links)

### Project references

- [Architecture](ARCHITECTURE.md)
- [Runtime setup reference](RUNTIME_SETUP.md)
- [MCP setup reference](MCP_SETUP.md)
- [Changelog](CHANGELOG.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)
- [Release history](https://github.com/EllisMorrow/Caelune/releases)

## Development

```powershell
# Desktop GUI
.\scripts\run_gui.ps1

# CLI status and query
.\scripts\run.ps1 status
.\scripts\run.ps1 query "your question"

# Build Windows packages
.\scripts\build_exe.ps1

# MCP self-check from source
python launcher_mcp.py --mcp-selfcheck
```

Developer orientation and architecture links live in [Development and Architecture](https://github.com/EllisMorrow/Caelune/wiki/Development-and-Architecture).

## License and third-party software

Caelune is released under the [MIT License](LICENSE). It relies on open-source projects including PySide6, SQLite, LanceDB, Apache Arrow, PyTorch, sentence-transformers, Transformers, BGE models, PyPDF, Apache Tika, Eclipse Temurin, watchdog, PyInstaller, and the Model Context Protocol SDK.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the repository-level legal and distribution notices.

> [!NOTE]
> Caelune and its retrieval results are provided without warranty. Verify important results, maintain backups, and do not use retrieved context or downstream AI output as the sole basis for medical, legal, financial, safety-critical, or other high-stakes decisions.
