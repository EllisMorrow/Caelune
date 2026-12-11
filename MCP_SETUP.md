# Caelune MCP Setup

## What It Is

`Caelune MCP Server` is the read-only, headless MCP interface for Caelune's local retrieval core.

V1 deliberately keeps the surface small, read-only, and durable:

- transport: `stdio`
- MCP tools: `omniclip.status`, `omniclip.find_documents`, `omniclip.search`, `omniclip.read`
- read-only CLI mode: `Caelune-MCP.exe cli status|query|read`
- no GUI startup
- no write/build/delete/config operations
- no prompts/resources yet

The MCP server is a second shell over the same retrieval core. It is not a second backend.

The `omniclip.*` tool IDs remain unchanged as protocol-level compatibility aliases. Existing MCP clients and saved automations can therefore upgrade to Caelune without rewriting their tool calls.

## Delivery Shape

Packaged releases now come in three distinct forms:

- `Caelune-vX.Y.Z-win64.zip`
  - desktop GUI package
  - use this when you want the full desktop app for indexing, Runtime management, and normal daily use
- `Caelune-MCP-vX.Y.Z-win64.zip`
  - manual MCP package
  - use this when you want to point a local MCP client directly at `Caelune-MCP.exe`
- `caelune-mcp-win-x64-vX.Y.Z.mcpb`
  - MCPB package for the official MCP Registry and MCPB-aware clients
  - use this when you want a standard Registry-friendly distribution artifact instead of a raw ZIP

## Which Package Should You Download?

Use this rule of thumb:

- want the desktop app: download the GUI ZIP
- want to manually configure Jan.ai / OpenClaw / Claude Desktop / Cursor / Cline: download the MCP ZIP
- want the Registry/MCPB route: use the `.mcpb` package

The ZIP packages stay useful for users who prefer manual file-based setup. The `.mcpb` package is the standard publishable asset for the MCP Registry line.

## First-Time Setup & Connecting an Existing Index

`Caelune-MCP.exe` (whether from the `.mcpb` bundle or MCP ZIP) is **strictly read-only** — it never selects vaults, downloads models, or builds indexes on its own.

### Case A: First time using Caelune (no index yet)

1. Download the Windows Desktop App (`Caelune-vX.Y.Z-WIN-EXE.zip`) from GitHub Releases:
   `https://github.com/EllisMorrow/Caelune/releases`
2. Open `Caelune.exe`, choose your local Markdown/Logseq notes folder (and optionally configure Runtime, PDF, or Tika extensions), and build your first index.
3. Return to MCP or CLI and check `omniclip.status` (or `Caelune-MCP.exe cli status`).

### Case B: You already built an index in Caelune before

You do **not** need to rebuild your index if MCP/CLI reports missing vaults or indexes — check `data_root` in `omniclip.status` / `Caelune-MCP.exe cli status` first:

- If your existing index lives in a custom data folder, pass `--data-root <existing_data_dir>` to `Caelune-MCP.exe` or set `CAELUNE_DATA_ROOT=<existing_data_dir>` (or `OMNICLIP_DATA_ROOT=<existing_data_dir>`) in your MCP client config / shell environment.

### Read-Only CLI Usage (`Caelune-MCP.exe cli`)

```powershell
.\Caelune-MCP.exe cli --help
.\Caelune-MCP.exe cli status --json
.\Caelune-MCP.exe cli query "project roadmap" --vaults all --json
.\Caelune-MCP.exe cli read <ref_from_query> --before 1 --after 1 --json
```

If an index is ready for keyword matching (`lexical_only`) while semantic Runtime or local models are not installed yet, search continues to work immediately in keyword mode; open `Caelune.exe` whenever you want to enable semantic hybrid search.

## Tools

### `omniclip.status`

Use this first when a client wants to understand which vaults are configured, which `data_root` is active, whether search is ready, whether the default mode is degraded, and what exact next step is needed.

The structured result includes at least:

- `version`
- `query_ready`
- `setup_state` (`no_vault_configured | index_building | index_missing | ready_lexical_only | ready`)
- `default_mode`
- `semantic_runtime_ready`
- `degraded_default`
- `device`
- `available_families`
- `active_vault_id`
- `vaults`
- `data_root`
- `runtime_root`
- `runtime_preferred_root`
- `snapshot_id`
- `warnings`
- `guidance`
- `next_steps`
- `last_selfcheck_ok`

### `omniclip.search`

Read-only local knowledge retrieval across:

- `markdown`
- `pdf`
- `tika`

Inputs:

- `query` (required)
- `query_mode` (optional, `hybrid` or `lexical-only`; default `hybrid`)
- `allowed_families` (optional)
- `vaults` (optional list of vault IDs/names/paths or `["all"]`; defaults to active vault when omitted)
- `top_k` (default `5`, max `8`)
- `max_snippet_chars` (default `800`, max `1200`)

Outputs always include both:

- `structuredContent` (hits include an opaque scoped `ref` for `omniclip.read`)
- `content`

The server also makes degradation explicit:

- `effective_mode = hybrid | lexical_only | mixed`
- `degraded = true | false`
- `warnings = [...]`
- `unavailable_sources = [...]` when requested extension families (`pdf`, `tika`) are disabled, unindexed, or temporarily locked
- `guidance` / `next_steps` when applicable

### `omniclip.read`

Expand a matched passage and adjacent chunks from the same note/document using an opaque `ref` returned by `omniclip.search` (or `Caelune-MCP.exe cli query`). Raw filesystem paths are rejected.

Inputs:

- `ref` (single passage, e.g. `v1:<vault_id>:<source_family>:<chunk_id>`)
- `refs` (1–8 references in a batch, supplied in place of `ref`)
- `before_chunks` (default `1`, `0-5`)
- `after_chunks` (default `1`, `0-5`)
- `max_chars` (default `4000`, `200-12000`)

A batch returns a shared list of passages, a passage-ID list for each reference, and individual errors. The character budget covers the entire batch. In the CLI, pass multiple references as positional arguments to the read command.

If you only installed MCP or CLI, [download the Windows desktop ZIP](https://github.com/EllisMorrow/Caelune/releases/latest), extract it, and start Caelune.exe to select your notes and build an index. The [GitHub project](https://github.com/EllisMorrow/Caelune) has setup instructions. To connect an existing index, set CAELUNE_DATA_ROOT to the desktop app's data directory or pass that directory with --data-root.

## Headless Self-Check

### From source

```powershell
python launcher_mcp.py --mcp-selfcheck
```

### From packaged MCP build

```powershell
.\Caelune-MCP.exe --mcp-selfcheck
```

This writes a shared self-check record under:

```text
%APPDATA%\Caelune\shared\mcp_selfcheck.json
```

The self-check is meant to verify:

- headless bootstrap works
- Runtime can be seen
- QueryService can be created
- status can be returned
- a minimal search can run

## Runtime and Data Paths

The MCP server follows the same storage rules as the desktop app:

- shared app data lives under `%APPDATA%\Caelune\shared`
- per-workspace data remains workspace-scoped
- Runtime prefers the shared AppData sidecar root
- healthy legacy Runtime folders may still be reused

The MCP server is strictly read-only, but it can still report degraded search if Runtime or local semantic dependencies are incomplete.

## Logging Rules

For stdio MCP compatibility:

- `stdout` is reserved for MCP protocol traffic
- logs and crash details go to `stderr` and the normal file-log system

Do not add plain `print()` diagnostics to MCP request handling.

## Official MCP Registry / MCPB

Caelune now keeps a first-class Registry publishing line.

The Registry metadata lives in the repository root as:

- `server.json`

The current public discovery identity is:

- `io.github.EllisMorrow/caelune-mcp`

The MCPB manifest uses the same `io.github.EllisMorrow/caelune-mcp` identity. If an MCPB-aware client previously installed a pre-Caelune legacy package, remove that old extension once before installing the Caelune package. Existing MCP tool calls remain compatible because `omniclip.status` and `omniclip.search` are unchanged.

The standard publishable artifact is:

- `caelune-mcp-win-x64-vX.Y.Z.mcpb`

Important difference:

- the ZIP package is for people who manually point a client at `Caelune-MCP.exe`
- the `.mcpb` package is for Registry publishing and MCPB-aware distribution flows

### Maintainer Publish Order

If you maintain releases for the project, keep this exact order:

1. build the GUI ZIP, MCP ZIP, and `.mcpb`
2. calculate the `.mcpb` SHA256
3. upload all assets to a GitHub Release
4. make sure the Release is **public**, not Draft
5. confirm `server.json` points to the final public `.mcpb` URL and SHA256
6. publish to the MCP Registry

Do **not** try to publish the Registry entry against a Draft Release URL. The Registry validator will see a public `404` and reject the publish attempt.

### Publisher Note

The Registry publish tool should follow the official MCP Registry quickstart. Treat `mcp-publisher` as the official publisher binary/tooling line from the Registry docs instead of assuming it is an npm package name.

## Example Client Configurations

Example config files live under:

- `examples/mcp/claude_desktop.json`
- `examples/mcp/cursor.json`
- `examples/mcp/cline.json`
- `examples/mcp/openclaw.json`

Replace the executable path with the actual location of `Caelune-MCP.exe` on your machine.

## Jan.ai Reference Setup

Use these values when adding a new MCP server in Jan.ai:

- `Server Name`: `Caelune`
- `Transport Type`: `STDIO`
- `Command`: full path to `Caelune-MCP.exe`
- `Arguments`: leave empty
- `Environment Variables`: leave empty unless you intentionally overrode your data root or runtime root

Example:

```text
D:\Apps\Caelune\dist\Caelune-MCP-v0.5.6\Caelune-MCP.exe
```

## OpenClaw Reference Setup

OpenClaw usually reads MCP server definitions from its config file instead of a visual form.

Typical config location:

```text
%USERPROFILE%\.openclaw\openclaw.json
```

Add or merge an `mcpServers` block like this:

```json
{
  "mcpServers": {
    "caelune": {
      "transport": "stdio",
      "command": "D:\\Apps\\Caelune\\dist\\Caelune-MCP-v0.5.6\\Caelune-MCP.exe",
      "args": []
    }
  }
}
```

Important notes:

- do not replace your whole config if OpenClaw already has other settings
- only merge the `mcpServers.caelune` entry into the existing file
- restart OpenClaw or its gateway/runtime process after saving

If you use a custom data root or runtime root, add the required environment variables in the same MCP server block according to your local layout.

## First-time setup or reconnecting an existing library

1. On the [latest release page](https://github.com/EllisMorrow/Caelune/releases/latest), download the Windows desktop ZIP named **Caelune-v…-WIN-EXE.zip**. Extract it and run **Caelune.exe**.
2. Choose your notes folder in the desktop app and build the index from **Start**. Set up PDF and Tika separately under **Extensions** if you want those sources.
3. In your MCP client, point the server environment variable **CAELUNE_DATA_ROOT** at the desktop app's **data directory**. For CLI, supply that directory with **--data-root**. It contains Caelune's indexes and settings. Your notes folder contains the original documents.
4. Reconnect the MCP client and run **omniclip.status**, or run **cli status --json**. Check that the expected vault is listed and ready.

If you already built an index in the desktop app but MCP or CLI cannot find it, open **Config → Start** in Caelune.exe and copy the **Data directory** shown there. Then start at step 3 with that directory. The [GitHub project](https://github.com/EllisMorrow/Caelune) links to the desktop documentation and downloads.

## CLI examples

Open PowerShell in the extracted MCP ZIP directory. Substitute your own data directory and copy references from the query response.

~~~powershell
.\Caelune-MCP.exe cli status --data-root "D:\Caelune-data" --json
.\Caelune-MCP.exe cli query "Al Brooks" --mode lexical --data-root "D:\Caelune-data" --json
.\Caelune-MCP.exe cli query "What patterns recur in my trading reviews?" --mode hybrid --vaults all --json
.\Caelune-MCP.exe cli read "<first-ref>" "<second-ref>" --before 1 --after 1 --max-chars 4000 --json
~~~

The last two commands use the default data directory or the directory set via **CAELUNE_DATA_ROOT**. Omit **--json** to display human-readable output. Without **--vaults**, search uses the active vault.

## MCP tool examples

For a known phrase, call **omniclip.search** with arguments such as:

~~~json
{"query":"Al Brooks","query_mode":"lexical-only","allowed_families":["markdown","pdf"]}
~~~

For a broad question, use **hybrid**, the default. Read **effective_mode** in the response to see what ran. To expand multiple results, pass their references to **omniclip.read**:

~~~json
{"refs":["<first-ref>","<second-ref>"],"before_chunks":1,"after_chunks":1,"max_chars":4000}
~~~

Each result maps to **passage_ids** in the shared **passages** list. Use those IDs when citing a result. **errors** lists references that could not be read, while **truncated** indicates that the batch budget limited the displayed text. For a stale reference, search again and copy the new reference.

## Find a document, then search inside it

Use **omniclip.find_documents** with a title, filename, or relative path. You can pass **vaults** and **allowed_families** to select the libraries and source types to inspect. The response is based on indexed document metadata.

Pass a returned **document_id** to **omniclip.search** within the same vault selection. For a folder, pass **directory** such as **journals/2026**. Directory matching includes descendants and respects folder boundaries. Markdown paths are relative to the vault. For extension files, the path can be relative to the vault or a configured extension source folder. Use a document ID to select one exact file when names repeat.

~~~powershell
.\Caelune-MCP.exe cli find "Al Brooks" --vaults all --json
.\Caelune-MCP.exe cli query "stop loss" --vaults all --document-id "<document_id>" --json
.\Caelune-MCP.exe cli query "review" --directory "journals/2026" --json
~~~

The scope applies before keyword and vector candidates are selected. For multi-vault searches, **searched_vaults[].timing_ms** reports time to open each vault, resolve the scope, and run the query. **stages** provides the query's lexical, vector, fusion, rerank, and finalization measurements when available. These measurements exclude client transport and response formatting.

## Troubleshooting

| Status or symptom | What to do |
| --- | --- |
| No configured vault | Check the reported data directory. Connect an existing desktop index or follow the first-time desktop setup above. |
| Vault exists but the index is missing or unfinished | Open the desktop app for that data directory and build or resume the named vault. |
| Search runs in keyword mode unexpectedly | Check the reported effective mode and warnings. Use desktop Runtime settings to configure semantic search when needed. |
| PDF or Tika was skipped | Inspect **unavailable_sources**. Enable or index that source in desktop Extensions, or retry after a concurrent write finishes. |
| One vault was skipped in a cross-vault query | Inspect **skipped_vaults** and check that vault's status. Other ready vaults can still return hits. |

## How To Ask Your AI

After the MCP server is connected, you can speak to the AI naturally. Good examples:

- `Use Caelune to search my local knowledge base for "project roadmap" and summarize the useful parts.`
- `Call omniclip.status first and tell me whether my local vault is ready.`
- `Search only PDF results in Caelune for "attention mechanism".`
- `Find notes about "my thinking model" in Caelune and show me the top 5 snippets with sources.`

The most important habit is to tell the AI:

- what topic you want
- whether you only want `markdown`, `pdf`, or `tika`
- whether you want short answers or source-backed snippets

## Important Reminder

`Caelune-MCP.exe` is read-only. It does not build indexes, delete data, or change your configuration.

You should still use the desktop app to:

- build or rebuild indexes
- manage Runtime
- configure extension formats
- maintain your local knowledge base setup

## Notes

- V1 is intentionally `stdio`-only.
- V1 is intentionally `tools`-only.
- V1 intentionally does not expose index building, cleanup, file mutation, or config mutation.
- Future `Streamable HTTP` support is planned as a separate follow-up line rather than bolted onto this first transport.
