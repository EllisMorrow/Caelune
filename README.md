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
| Understand Runtime, models, CPU, CUDA, DirectML, or resource messages | [Runtime and Models](https://github.com/EllisMorrow/Caelune/wiki/Runtime-and-Models) |
| Keep indexes current after editing notes | [Knowledge Bases and Live Watch](https://github.com/EllisMorrow/Caelune/wiki/Knowledge-Bases-and-Live-Watch) |
| Connect an AI client through MCP | [MCP Integration](https://github.com/EllisMorrow/Caelune/wiki/MCP-Integration) |
| Diagnose a problem safely | [Troubleshooting](https://github.com/EllisMorrow/Caelune/wiki/Troubleshooting) |

**Upgrading from 0.7.4?** Keep your data directory, model and runtime to reuse the index. If a previous runtime or CUDA install was interrupted, open **Config → Runtime** and run **Repair / install** again on that component — fully downloaded packages that pass SHA256 verification are reused from the local cache when intact, with no need to delete models or rebuild indexes. [See what changed in 0.7.5](https://github.com/EllisMorrow/Caelune/releases/tag/v0.7.5).

**Reading and copying** · Use Reading view for a centered text column on wide screens. When **Full Context** is open, clicking or arrowing through search results jumps directly to the matching snippet. Press Ctrl+F to search within a panel. Ctrl+C copies selected text. Ctrl+Shift+C copies the current context when the search is idle.

**Search and appearance** · Selecting a single query source in the Query Console is usually noticeably faster than querying multiple sources at once. The desktop app keeps query models loaded by default. Choose **30 minutes** in model settings to release them after an idle period. Memory pressure can still trigger an earlier release. In appearance settings, preview both modes of each of ten themes. The sun/moon button switches mode and turns off system tracking.

**Optional GPU acceleration** · NVIDIA users can start with Torch + CUDA. ONNX + DirectML lets compatible AMD and Intel GPUs accelerate semantic indexing, search and reranking. [Set up and verify acceleration](https://github.com/EllisMorrow/Caelune/wiki/Runtime-and-Models#onnx-acceleration)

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

- **Broad CPU and GPU support** — Choose the device that performs best for your workload under Config → Index & performance. Start with Auto or select GPU or CPU explicitly.
- **Local-first storage** — indexes, configuration, models, logs, and Runtime payloads stay under the active local data root.
- **Markdown and Logseq awareness** — understands Markdown content plus common Logseq properties, block references, and embeds.
- **Reading and recall** — Switch between tables and cards, navigate long passages with the outline and focus mode, and opt into local query history and release checks.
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
- Since v0.7.2, both modes query GitHub’s latest release API. For automatic checks only, a local marker limits requests for each release’s version-specific `latest.json` to one attempt per Windows installation across restarts and user accounts. The marker is an empty file named after the release under `%ProgramData%\Caelune\release-checks`. If the marker cannot be created, the manifest request is skipped. A failed attempt is not repeated. Clearing markers or reinstalling Windows can repeat a count. Published v0.6.0 clients may still fetch the file daily. No notes, queries, paths or unique device IDs are sent. GitHub and its download infrastructure receive normal network metadata such as IP address, request time and a generic client name. The asset download count can indicate check volume, including repeat or automated downloads. It cannot measure unique users.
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
