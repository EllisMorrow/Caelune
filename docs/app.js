(() => {
  const STORAGE_KEY = "caelune-site-language";
  const LEGACY_STORAGE_KEY = "omniclip-site-language";
  const HTML_KEYS = new Set(["hero_title"]);

  const translations = {
    en: {
      page_title: "Caelune | Private Knowledge, Local Retrieval",
      page_description: "Search private Markdown, PDF, and Tika-backed documents locally on Windows. Use hybrid retrieval in the desktop app or connect AI clients through a read-only MCP server.",
      skip: "Skip to main content",
      nav_features: "Features",
      nav_workflow: "Workflow",
      nav_interface: "Interface",
      nav_download: "Download",
      nav_menu_open: "Open navigation menu",
      nav_menu_close: "Close navigation menu",
      demo_nav: "Try it",
      demo_label: "INTERACTIVE DEMO",
      demo_title: "Remember the idea, but not the words?",
      demo_intro: "Choose a sample question, open a match and check the original passage. This demo uses fictional documents and never reads your files.",
      try_demo: "Try the demo",
      release_link: "Release notes & all downloads",
      hero_eyebrow: "Caelune · Local search for Windows",
      hero_title: "Search your files<br>in your words.",
      hero_lead: "Ask a question across your notes, PDFs and documents. Check the original passages, then choose what to share with AI.",
      hero_scroll_hint: "Explore a sample search",
      download_windows: "Download for Windows",
      view_source: "View source",
      fact_local: "Your files stay local",
      fact_models: "CPU or GPU",
      fact_license: "Free & open source",
      signal_formats: "One search surface",
      signal_hybrid: "Hybrid retrieval",
      signal_models: "Local embedding and reranking",
      signal_privacy_title: "Zero telemetry",
      signal_privacy: "No usage tracking",
      features_kicker: "EVERYDAY SEARCH",
      features_title: "From a question to a passage you can check.",
      features_intro: "Search across formats, check the source and keep control of what you copy.",
      feature_hybrid_title: "Search by wording or meaning",
      feature_hybrid_body: "Find an exact phrase or describe an idea in your own words. Optional reranking brings closer matches to the top.",
      feature_watch_title: "Keep notes up to date",
      feature_watch_body: "Live watch waits for you to finish editing, then updates the index for changed notes.",
      feature_control_title: "You control the context",
      feature_control_body: "Inspect sources, select results, filter sensitive pages, and copy only the evidence you want.",
      feature_formats_title: "Beyond Markdown",
      feature_formats_body: "PDF and Apache Tika-backed formats use isolated indexes and background tasks that do not block the interface.",
      feature_runtime_title: "Use the hardware you have",
      feature_runtime_body: "Auto uses NVIDIA CUDA with Torch or a verified DirectML GPU with ONNX. Check the Activity Log for the device used.",
      feature_mcp_title: "Read-only MCP",
      feature_mcp_body: "Let compatible AI clients search and read the same local index through four read-only tools.",
      workflow_kicker: "FROM FOLDER TO RESULT",
      workflow_title: "Start with a folder you already use.",
      workflow_intro: "Keep your folders and writing habits. Caelune works around them.",
      workflow_visual_caption: "Search local Markdown, PDF, and other documents, review source-linked results directly, or provide selected evidence to AI.",
      workflow_one_title: "Choose your folders",
      workflow_one_body: "Add a Markdown vault and optional PDF or Tika directories. Each workspace stays isolated.",
      workflow_two_title: "Build the local index",
      workflow_two_body: "Create lexical and semantic indexes locally, with visible progress and resumable work.",
      workflow_three_title: "Retrieve grounded context",
      workflow_three_body: "Search in the desktop app, copy selected context, or expose results through read-only MCP.",
      boundary_kicker: "CLEAR PRIVACY BOUNDARY",
      boundary_title: "Your files stay local. You choose what to share.",
      boundary_body: "Caelune builds the index and searches on your computer. Check what you copy or let a connected AI client read.",
      boundary_stays: "Stays local",
      boundary_stays_body: "Source files, indexes, embeddings, configuration, and query execution.",
      boundary_moves: "What you share",
      boundary_moves_body: "Selected clipboard context or read-only MCP search results.",
      boundary_network: "Network is optional",
      boundary_network_body: "Downloads and optional GitHub update checks use the network. Automatic checks are off by default.",
      mcp_kicker: "READ-ONLY MCP BRIDGE",
      mcp_title: "One local index, available to compatible AI clients.",
      mcp_body: "Caelune exposes only status and search over stdio—no write, delete, or file-editing tools.",
      mcp_setup: "Read MCP setup",
      mcp_registry: "MCP Registry API",
      mcp_tab_flow: "Tool flow",
      mcp_tab_config: "Client config",
      mcp_stdio_tag: "stdio · read-only",
      mcp_ready: "ready · hybrid",
      mcp_results: "15 sourced results",
      mcp_note: "Your client receives selected evidence. Your archive remains local.",
      mcp_config_hint: "Claude Desktop / Cursor / OpenClaw",
      mcp_copy: "Copy JSON",
      mcp_copied: "Copied ✓",
      desktop_shots: "Desktop screenshots",
      shot_hint: "Sample notes · Select the image to open it at full resolution.",
      shot_query: "Query console",
      shot_results: "Results and details",
      interface_kicker: "DESKTOP INTERFACE",
      interface_title: "A closer look at the desktop app",
      interface_intro: "Switch between search and reading views. Open a screenshot to inspect the details.",
      real_interface_badge: "SAMPLE DATA",
      real_interface_title: "Explore three searches",
      real_interface_body: "Select the passages you would share with AI.",
      preset_notes: "Decisions",
      preset_pdf: "Research",
      preset_tika: "Office files",
      runtime_ready: "Runtime ready · CUDA",
      tab_query: "Query",
      tab_results: "Results",
      tab_config: "Config",
      tab_log: "Activity log",
      live_query_kicker: "QUERY CONSOLE",
      live_query_title: "Search your local knowledge base",
      search_button: "Search",
      wb_open_results: "View results →",
      live_min_relevance: "Min relevance",
      live_result_count: "Result count",
      live_query_sources: "Search sources",
      live_stage_lexical: "Lexical",
      live_stage_semantic: "Semantic",
      live_stage_fusion: "Fusion",
      live_stage_rerank: "Rerank",
      live_stage_context: "Context",
      live_results_kicker: "RESULTS AND DETAILS",
      live_results_title: "Review evidence before using it",
      live_filter_titles: "Filter titles",
      live_filter_sensitive: "Sensitive content",
      live_col_page: "Page",
      live_col_reason: "Why it matched",
      live_col_relevance: "Relevance",
      live_snippet_label: "SNIPPET DETAILS",
      wb_config_kicker: "WORKSPACE & RUNTIME",
      wb_config_title: "Isolated indexes and local hardware acceleration",
      wb_config_badge: "Auto · CUDA available",
      wb_cfg_vault_title: "Vault & Extension Roots",
      wb_cfg_vault_body: "Markdown vaults, PDF directories, and Tika sources stay in separate workspaces and indexes.",
      wb_cfg_watch_title: "Event-driven Live Watch",
      wb_cfg_watch_body: "Debounces edits into quiet batch updates and runs isolated child workers to release memory.",
      wb_cfg_watch_tag: "Calm batch mode",
      wb_cfg_guard_title: "Memory & Sandbox Guards",
      wb_cfg_guard_body: "PDF preflight runs in a memory-capped worker; Tika binds 127.0.0.1 with checksum & PID verification.",
      wb_log_kicker: "ACTIVITY LOG",
      wb_log_title: "Visible execution stages and recovery notes",
      wb_log_badge: "Local audit trail",
      wb_log_1_tag: "RUNTIME",
      wb_log_1_body: "Auto probe selected NVIDIA CUDA for BGE-M3 embedding & cross-encoder rerank.",
      wb_log_2_tag: "WATCH",
      wb_log_2_body: "Incremental batch reconciled 4 modified Markdown notes in 0.4s; watcher returned to idle.",
      wb_log_3_tag: "PDF WORKER",
      wb_log_3_body: "Isolated subprocess parsed 2 PDF pages under JobObject memory guard; source metadata preserved.",
      wb_log_4_tag: "MCP",
      wb_log_4_body: "Read-only stdio self-check passed; serving omniclip.status, omniclip.find_documents, omniclip.search, and omniclip.read.",
      interface_start_label: "START",
      interface_start_title: "Runtime and index status",
      status_runtime: "Runtime ready",
      status_detected: "Detected",
      status_index: "Semantic index",
      status_ready: "Ready",
      status_watch: "Incremental watch",
      status_waiting: "Waiting for changes",
      interface_formats_label: "EXTENSIONS",
      interface_formats_title: "Isolated format pipelines",
      format_background: "Background indexing",
      format_documents: "Tika-supported documents",
      download_kicker: "GET STARTED",
      download_title: "Start searching your own library.",
      download_body: "Extract the entire ZIP and open Caelune.exe. For semantic search, download the model and runtime in the app, then build your index.",
      download_meta: "Windows 10 / 11 (64-bit) · Latest v0.7.2 · CPU · CUDA · DirectML · MIT Open Source",
      read_docs: "Read installation guide",
      pkg_gui_title: "Desktop setup guide",
      pkg_gui_body: "Start here to add folders and build your first index. The desktop ZIP is all you need to get started.",
      pkg_mcp_title: "Connect an AI client",
      pkg_mcp_body: "Standalone headless Caelune-MCP.exe for Claude Desktop, Cursor, Cline, Jan.ai, or OpenClaw.",
      pkg_mcpb_title: "Download the MCP extension",
      pkg_mcpb_body: "Standard Registry-friendly extension package. Build your first index in the desktop app beforehand.",
      footer_tagline: "Private knowledge. Local retrieval.",
      footer_releases: "Releases",
      wb_stage_names: [
        "Lexical recall · 1/5",
        "Semantic recall · 2/5",
        "Hybrid fusion · 3/5",
        "Reranking · 4/5",
        "Context ready · 5/5"
      ],
      wb_selection_tpl: "{selected} / {total} selected for context",
      wb_score_label: "Score"
    },
    zh: {
      page_title: "Caelune（凯露恩）| 私人知识，本地检索",
      page_description: "在 Windows 本地检索私人 Markdown、PDF 与 Tika 文档。通过桌面端使用混合检索，或用只读 MCP 连接兼容的 AI 客户端。",
      skip: "跳到主要内容",
      nav_features: "核心功能",
      nav_workflow: "使用流程",
      nav_interface: "软件界面",
      nav_download: "下载",
      nav_menu_open: "打开导航菜单",
      nav_menu_close: "关闭导航菜单",
      demo_nav: "体验检索",
      demo_label: "交互演示",
      demo_title: "记得大意，忘了原文？",
      demo_intro: "换一个示例问题，点开结果，看看原文为什么匹配。演示使用虚构资料，不会读取你的文件。",
      try_demo: "体验检索",
      release_link: "更新说明与全部下载",
      hero_eyebrow: "凯露恩 · Windows 本地知识检索",
      hero_title: "让积累的知识<br>随时找得到",
      hero_lead: "用自己的话搜索笔记、PDF 和其他文档。回到原文核对，再把选中的片段交给 AI。",
      hero_scroll_hint: "向下体验检索",
      download_windows: "下载 Windows 版",
      view_source: "查看源代码",
      fact_local: "资料留在本机",
      fact_models: "支持 CPU 和 GPU",
      fact_license: "免费开源",
      signal_formats: "一个查询入口",
      signal_hybrid: "混合检索",
      signal_models: "本地向量与重排",
      signal_privacy_title: "零遥测",
      signal_privacy: "不收集使用数据",
      features_kicker: "日常检索",
      features_title: "从一句提问，找到有出处的原文",
      features_intro: "一次搜索多种格式，核对来源，自主选择要复制的内容。",
      feature_hybrid_title: "按原词或意思查找",
      feature_hybrid_body: "记得原词就直接搜，只记得大意也可以提问。还可以开启重排，让更相关的结果靠前。",
      feature_watch_title: "笔记变了，索引跟着更新",
      feature_watch_body: "开启热监听后，等你停下编辑，程序会自动更新有改动的笔记。",
      feature_control_title: "上下文由你控制",
      feature_control_body: "检查来源、选择结果、过滤敏感页面，只复制你真正需要的证据。",
      feature_formats_title: "不止 Markdown",
      feature_formats_body: "PDF 与 Apache Tika 格式使用隔离索引和后台任务，与笔记库分开管理。",
      feature_runtime_title: "用好现有电脑",
      feature_runtime_body: "Auto 可通过 Torch 使用 NVIDIA CUDA，或通过 ONNX 使用已验证的 DirectML 显卡。实际使用的设备可在活动日志中查看。",
      feature_mcp_title: "只读 MCP",
      feature_mcp_body: "兼容的 AI 客户端可通过四个只读工具检索并精读同一个本地索引。",
      workflow_kicker: "从目录到结果",
      workflow_title: "从你常用的文件夹开始",
      workflow_intro: "目录结构和写作习惯照旧，Caelune 只负责把内容变得可查。",
      workflow_visual_caption: "在本地查询 Markdown、PDF 和其他文档，直接查看带来源的结果，或将选定证据提供给 AI。",
      workflow_one_title: "选择知识目录",
      workflow_one_body: "添加 Markdown 知识库，并按需加入 PDF 或 Tika 目录；不同工作区彼此隔离。",
      workflow_two_title: "建立本地索引",
      workflow_two_body: "在本机建立字面与语义索引，过程可见，并支持继续未完成的任务。",
      workflow_three_title: "提取有根据的上下文",
      workflow_three_body: "在桌面端查询、复制选定上下文，或通过只读 MCP 返回检索结果。",
      boundary_kicker: "清楚的隐私边界",
      boundary_title: "文件留在本地，分享范围由你决定",
      boundary_body: "建库和检索都在本机完成。交给 AI 前，请留意复制的内容和已连接客户端的读取范围。",
      boundary_stays: "始终留在本机",
      boundary_stays_body: "源文件、索引、向量、配置与查询执行过程。",
      boundary_moves: "可以分享的内容",
      boundary_moves_body: "你选择的剪贴板上下文，或只读 MCP 返回的搜索结果。",
      boundary_network: "联网不是常态",
      boundary_network_body: "下载软件和组件、向 GitHub 检查更新时需要网络。自动检查默认关闭。",
      mcp_kicker: "只读 MCP 桥接",
      mcp_title: "一个本地索引，供兼容的 AI 客户端调用。",
      mcp_body: "Caelune 只通过 stdio 提供状态和搜索，不提供写入、删除或修改文件的工具。",
      mcp_setup: "阅读 MCP 接入指南",
      mcp_registry: "MCP Registry 接口",
      mcp_tab_flow: "调用流程",
      mcp_tab_config: "客户端配置",
      mcp_stdio_tag: "stdio · 只读",
      mcp_ready: "已就绪 · 混合模式",
      mcp_results: "15 条带来源结果",
      mcp_note: "客户端得到选定证据，完整知识库继续留在本地。",
      mcp_config_hint: "Claude Desktop / Cursor / OpenClaw",
      mcp_copy: "复制 JSON",
      mcp_copied: "已复制 ✓",
      desktop_shots: "客户端实机截图",
      shot_hint: "使用虚构笔记演示 · 点击图片查看高清原图。",
      shot_query: "查询台",
      shot_results: "结果与详情",
      interface_kicker: "桌面端界面",
      interface_title: "看看真实的软件界面",
      interface_intro: "切换查看查询台与阅读界面，点击截图可放大。",
      real_interface_badge: "示例资料",
      real_interface_title: "试试三种检索",
      real_interface_body: "勾选你想交给 AI 的片段。",
      preset_notes: "决策笔记",
      preset_pdf: "研究论文",
      preset_tika: "办公文档",
      runtime_ready: "Runtime 已就绪 · CUDA",
      tab_query: "查询",
      tab_results: "结果与详情",
      tab_config: "配置",
      tab_log: "活动日志",
      live_query_kicker: "查询台",
      live_query_title: "查询本地知识库",
      search_button: "查询",
      wb_open_results: "查看结果 →",
      live_min_relevance: "最低相关性",
      live_result_count: "查询条数",
      live_query_sources: "查询来源",
      live_stage_lexical: "字面召回",
      live_stage_semantic: "语义召回",
      live_stage_fusion: "融合排序",
      live_stage_rerank: "重排",
      live_stage_context: "组装上下文",
      live_results_kicker: "结果与详情",
      live_results_title: "使用前检查检索依据",
      live_filter_titles: "过滤页面标题",
      live_filter_sensitive: "过滤敏感内容",
      live_col_page: "页面",
      live_col_reason: "命中原因",
      live_col_relevance: "相关性",
      live_snippet_label: "片段详情",
      wb_config_kicker: "工作区与 RUNTIME",
      wb_config_title: "隔离的索引目录与本地硬件加速",
      wb_config_badge: "Auto · CUDA 可用",
      wb_cfg_vault_title: "知识库与扩展根目录",
      wb_cfg_vault_body: "Markdown 主库、PDF 目录与 Tika 目录各自保持独立工作区与索引。",
      wb_cfg_watch_title: "事件驱动增量监听",
      wb_cfg_watch_body: "按安静时间将修改聚合成批量更新，并通过一次性子进程及时释放内存。",
      wb_cfg_watch_tag: "克制批量模式",
      wb_cfg_guard_title: "内存与沙箱防护",
      wb_cfg_guard_body: "PDF 预检运行在受内存限制的独立子进程中；Tika 绑定 127.0.0.1 并校验哈希与 PID。",
      wb_log_kicker: "活动日志",
      wb_log_title: "可见的执行阶段与异常恢复记录",
      wb_log_badge: "本地运行审计",
      wb_log_1_tag: "RUNTIME",
      wb_log_1_body: "Auto 探测已选用 NVIDIA CUDA 运行 BGE-M3 向量化与交叉编码重排。",
      wb_log_2_tag: "热监听",
      wb_log_2_body: "增量批次在 0.4 秒内完成 4 篇修改笔记的索引同步，监听回到轻量空闲。",
      wb_log_3_tag: "PDF 子进程",
      wb_log_3_body: "受 JobObject 内存约束的隔离进程完成 2 页 PDF 解析，来源元数据已保留。",
      wb_log_4_tag: "MCP",
      wb_log_4_body: "只读 stdio 自检通过，当前提供 omniclip.status、omniclip.find_documents、omniclip.search 与 omniclip.read 工具。",
      interface_start_label: "开始",
      interface_start_title: "Runtime 与索引状态",
      status_runtime: "Runtime",
      status_detected: "检测通过",
      status_index: "语义索引",
      status_ready: "已就绪",
      status_watch: "增量监听",
      status_waiting: "等待文件变化",
      interface_formats_label: "拓展格式",
      interface_formats_title: "彼此隔离的格式管线",
      format_background: "后台建立索引",
      format_documents: "Tika 支持的文档格式",
      download_kicker: "开始使用",
      download_title: "开始检索自己的资料",
      download_body: "完整解压 ZIP，打开 Caelune.exe。首次使用语义检索时，在软件内下载模型和运行组件，再建立索引。",
      download_meta: "Windows 10 / 11（64位）· 最新版本 v0.7.2 · 支持 CPU、CUDA 与 DirectML · MIT 开源",
      read_docs: "阅读安装说明",
      pkg_gui_title: "桌面版上手指南",
      pkg_gui_body: "添加资料目录，建立第一个索引。只在桌面端使用，下载上面的 ZIP 即可。",
      pkg_mcp_title: "手动接入 AI 客户端",
      pkg_mcp_body: "无头运行包（Caelune-MCP.exe），适合手动接入 Claude Desktop、Cursor、Cline、Jan.ai 或 OpenClaw。",
      pkg_mcpb_title: "下载 MCP 扩展包",
      pkg_mcpb_body: "面向官方 MCP Registry 与支持 MCPB 客户端的标准分发包；使用前请先在桌面端完成建库。",
      footer_tagline: "私人知识，本地检索。",
      footer_releases: "版本下载",
      wb_stage_names: [
        "字面召回 · 1/5",
        "语义召回 · 2/5",
        "融合排序 · 3/5",
        "交叉重排 · 4/5",
        "上下文就绪 · 5/5"
      ],
      wb_selection_tpl: "已选 {selected} / {total} 条写入上下文",
      wb_score_label: "相关性"
    }
  };

  const scenarios = {
    notes: {
      en: {
        query: "What do I give up when I say yes?",
        hits: [
          {
            source: "Decision journal / Opportunity cost",
            family: "Markdown",
            reason: "Semantic match + Logseq block structure",
            score: 94,
            checked: true,
            snippet: "Opportunity cost is not only what you spend, but the compounding attention and optionality you quietly forfeit by saying yes to a second-best commitment."
          },
          {
            source: "Notes / Trade-offs",
            family: "Markdown",
            reason: "FTS5 exact phrase + heading link",
            score: 87,
            checked: true,
            snippet: "When evaluating engineering refactors, weigh immediate delivery speed against long-term cognitive load—every abstraction carries an ongoing opportunity cost."
          },
          {
            source: "Reading / Capital Allocation (p.14)",
            family: "PDF",
            reason: "Cross-encoder reranked semantic hit",
            score: 79,
            checked: false,
            snippet: "Page 14: Explicit capital budgets make opportunity costs visible before resources fragment across overlapping initiatives."
          }
        ]
      },
      zh: {
        query: "答应一件事时，我放弃了什么？",
        hits: [
          {
            source: "决策日志 / 机会成本",
            family: "Markdown",
            reason: "语义高度匹配 + Logseq 块结构加权",
            score: 94,
            checked: true,
            snippet: "机会成本不只是显性花费的时间或资金，更是当你答应一个次优选项时，隐性放弃的专注力与未来选择权。"
          },
          {
            source: "笔记 / 权衡取舍",
            family: "Markdown",
            reason: "FTS5 字面命中 + 标题结构关联",
            score: 87,
            checked: true,
            snippet: "评估架构重构时，应把短期交付速度与长期心智负担放在同一张表里比较——每一层抽象都有持续的机会成本。"
          },
          {
            source: "阅读摘录 / 资本配置 (第14页)",
            family: "PDF",
            reason: "交叉编码器重排命中",
            score: 79,
            checked: false,
            snippet: "第 14 页：显式预算约束能让机会成本在资源分散到多个并行项目之前就暴露出来。"
          }
        ]
      }
    },
    pdf: {
      en: {
        query: "How can I find better matches in long documents?",
        hits: [
          {
            source: "Papers / Retrieval-Augmented-Survey.pdf (p.8)",
            family: "PDF",
            reason: "PDF page-level semantic + rerank",
            score: 96,
            checked: true,
            snippet: "Page 8: Dense passage retrieval combined with late-stage cross-encoder reranking preserves recall precision even when chunk counts scale past 100k."
          },
          {
            source: "Papers / Hybrid-Lexical-Vector.pdf (p.3)",
            family: "PDF",
            reason: "Exact terminology + vector fusion",
            score: 89,
            checked: true,
            snippet: "Page 3: Reciprocal fusion prevents exact identifier queries from being diluted by broad semantic neighbors in long technical papers."
          },
          {
            source: "Notes / RAG Benchmark Takeaways",
            family: "Markdown",
            reason: "Cross-family corroborating note",
            score: 82,
            checked: false,
            snippet: "Local BGE-M3 + bge-reranker-v2-m3 consistently outperforms pure vector recall on domain jargon and mixed-language queries."
          }
        ]
      },
      zh: {
        query: "资料太长，怎样找出更相关的段落？",
        hits: [
          {
            source: "论文库 / Retrieval-Augmented-Survey.pdf (第8页)",
            family: "PDF",
            reason: "PDF 页级语义召回 + 交叉重排",
            score: 96,
            checked: true,
            snippet: "第 8 页：在片段规模突破十万级时，稠密召回配合末段交叉编码重排仍能保持稳定的证据精确率。"
          },
          {
            source: "论文库 / Hybrid-Lexical-Vector.pdf (第3页)",
            family: "PDF",
            reason: "精确术语命中 + 向量融合",
            score: 89,
            checked: true,
            snippet: "第 3 页：倒数排序融合可以避免精确标识符查询在长篇技术论文中被宽泛的语义近邻稀释。"
          },
          {
            source: "笔记 / RAG 基准测试复盘",
            family: "Markdown",
            reason: "跨格式来源互相印证",
            score: 82,
            checked: false,
            snippet: "在专业术语与中英混杂场景下，本地 BGE-M3 加 bge-reranker-v2-m3 的组合明显优于纯向量召回。"
          }
        ]
      }
    },
    tika: {
      en: {
        query: "What are the data retention rules for vendors?",
        hits: [
          {
            source: "Compliance / Security-Policy-2026.docx",
            family: "Tika",
            reason: "Tika extracted DOCX + FTS5 match",
            score: 93,
            checked: true,
            snippet: "Section 4.2: Private knowledge stores must remain on local workstations; external API transmission requires explicit user review per snippet."
          },
          {
            source: "Operations / Vendor-Audit-Matrix.xlsx",
            family: "Tika",
            reason: "Spreadsheet cell text + semantic hit",
            score: 85,
            checked: true,
            snippet: "Row 19 — Local-first tools: Verified zero-telemetry posture, isolated subprocess parsing, and read-only MCP boundary."
          },
          {
            source: "Reviews / Q3-Infra-Deck.pptx",
            family: "Tika",
            reason: "Slide notes semantic match",
            score: 78,
            checked: false,
            snippet: "Slide 11: Keep raw documents in existing directories; avoid cloud sync lock-in when auditing sensitive internal archives."
          }
        ]
      },
      zh: {
        query: "供应商评审对资料留存有什么要求？",
        hits: [
          {
            source: "合规档案 / Security-Policy-2026.docx",
            family: "Tika",
            reason: "Tika 解析 DOCX + FTS5 字面命中",
            score: 93,
            checked: true,
            snippet: "第 4.2 节：私有知识资料必须留存在本地工作站；向外部接口传递上下文前须经用户逐条确认筛选。"
          },
          {
            source: "运营文档 / Vendor-Audit-Matrix.xlsx",
            family: "Tika",
            reason: "表格文本提取 + 语义匹配",
            score: 85,
            checked: true,
            snippet: "第 19 行 — 本地优先工具：已核验零遥测策略、独立子进程解析隔离与只读 MCP 接口边界。"
          },
          {
            source: "季度复盘 / Q3-Infra-Deck.pptx",
            family: "Tika",
            reason: "幻灯片备注语义命中",
            score: 78,
            checked: false,
            snippet: "第 11 页：保留原始目录结构即可建库，避免在审计敏感资料时引入云端同步锁定。"
          }
        ]
      }
    }
  };

  document.documentElement.classList.add("js-ready");

  const languageButtons = [...document.querySelectorAll("[data-language]")];
  const textNodes = [...document.querySelectorAll("[data-i18n]")];
  const ariaNodes = [...document.querySelectorAll("[data-aria-zh]")];
  const altNodes = [...document.querySelectorAll("[data-alt-zh]")];
  const descriptionMeta = document.querySelector('meta[name="description"]');
  const ogTitle = document.querySelector('meta[property="og:title"]');
  const ogDescription = document.querySelector('meta[property="og:description"]');
  const twitterTitle = document.querySelector('meta[name="twitter:title"]');
  const twitterDescription = document.querySelector('meta[name="twitter:description"]');
  const siteHeader = document.querySelector(".site-header");
  const siteNav = document.querySelector(".site-nav");
  const menuToggle = document.querySelector(".menu-toggle");
  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  const state = {
    lang: "en",
    preset: "notes",
    tab: "results",
    selectedHitIndex: 0,
    checkedState: {
      notes: [true, true, false],
      pdf: [true, true, false],
      tika: [true, true, false]
    },
    stageTimer: null,
    currentStage: 4
  };

  function storedLanguage() {
    try {
      const params = new URLSearchParams(window.location.search);
      const paramLang = (params.get("lang") || "").toLowerCase();
      if (paramLang.startsWith("zh")) return "zh";
      if (paramLang.startsWith("en")) return "en";
      return window.localStorage.getItem(STORAGE_KEY)
        || window.localStorage.getItem(LEGACY_STORAGE_KEY);
    } catch (_error) {
      return null;
    }
  }

  function saveLanguage(language) {
    try {
      window.localStorage.setItem(STORAGE_KEY, language);
      const url = new URL(window.location.href);
      if (url.searchParams.has("lang")) {
        url.searchParams.set("lang", language);
        window.history.replaceState(null, "", url.toString());
      }
    } catch (_error) {
      // Disabled storage or history restrictions should not block switching.
    }
  }

  function preferredLanguage() {
    const resolved = storedLanguage();
    if (resolved === "en" || resolved === "zh") return resolved;
    return String(navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en";
  }

  function currentDictionary() {
    return translations[state.lang] || translations.en;
  }

  const shotButtons = document.querySelectorAll("[data-shot]");
  const shotLink = document.querySelector(".desktop-preview a");
  const shotImage = shotLink.querySelector("img");

  function showShot(active) {
    const lang = document.documentElement.lang;
    const results = active.dataset.shot === "results-details";
    const path = `./assets/readme-${active.dataset.shot}-${lang}.png`;
    shotButtons.forEach((button) => {
      button.classList.toggle("is-active", button === active);
      button.setAttribute("aria-pressed", String(button === active));
    });
    shotImage.width = results ? 4140 : 4062;
    shotImage.height = results ? 2760 : (lang === "en" ? 882 : 831);
    shotImage.alt = active.textContent;
    shotImage.src = path;
    shotLink.href = path;
  }

  shotButtons.forEach((button) => button.addEventListener("click", () => showShot(button)));

  function applyLanguage(language) {
    const nextLanguage = language === "zh" ? "zh" : "en";
    state.lang = nextLanguage;
    const dictionary = translations[nextLanguage];
    document.documentElement.dataset.lang = nextLanguage;
    document.documentElement.lang = nextLanguage === "zh" ? "zh-CN" : "en";
    document.body.dataset.language = nextLanguage;
    document.title = dictionary.page_title;

    textNodes.forEach((node) => {
      const key = node.dataset.i18n;
      const value = dictionary[key];
      if (typeof value !== "string") return;
      if (HTML_KEYS.has(key)) {
        node.innerHTML = value;
      } else {
        node.textContent = value;
      }
    });

    showShot(document.querySelector("[data-shot].is-active"));

    ariaNodes.forEach((node) => {
      if (!node.dataset.ariaEn) {
        node.dataset.ariaEn = node.getAttribute("aria-label") || "";
      }
      node.setAttribute("aria-label", nextLanguage === "zh" ? node.dataset.ariaZh : node.dataset.ariaEn);
    });

    altNodes.forEach((node) => {
      if (!node.dataset.altEn) {
        node.dataset.altEn = node.getAttribute("alt") || "";
      }
      node.setAttribute("alt", nextLanguage === "zh" ? node.dataset.altZh : node.dataset.altEn);
    });

    languageButtons.forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.language === nextLanguage));
    });

    syncMenuToggleLabel(dictionary);
    renderWorkbench();

    if (descriptionMeta) descriptionMeta.content = dictionary.page_description;
    if (ogTitle) ogTitle.content = dictionary.page_title;
    if (ogDescription) ogDescription.content = dictionary.page_description;
    if (twitterTitle) twitterTitle.content = dictionary.page_title;
    if (twitterDescription) twitterDescription.content = dictionary.page_description;
    saveLanguage(nextLanguage);
  }

  languageButtons.forEach((button) => {
    button.addEventListener("click", () => applyLanguage(button.dataset.language));
  });

  /* Mobile Menu */
  function syncMenuToggleLabel(dictionary = currentDictionary()) {
    if (!menuToggle) return;
    const isOpen = menuToggle.getAttribute("aria-expanded") === "true";
    menuToggle.setAttribute("aria-label", isOpen ? dictionary.nav_menu_close : dictionary.nav_menu_open);
  }

  function setMenuOpen(isOpen) {
    if (!siteHeader || !menuToggle) return;
    siteHeader.classList.toggle("menu-open", isOpen);
    menuToggle.setAttribute("aria-expanded", String(isOpen));
    syncMenuToggleLabel();
  }

  menuToggle?.addEventListener("click", () => {
    setMenuOpen(menuToggle.getAttribute("aria-expanded") !== "true");
  });

  siteNav?.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => setMenuOpen(false));
  });

  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || menuToggle?.getAttribute("aria-expanded") !== "true") return;
    setMenuOpen(false);
    menuToggle.focus();
  });

  document.addEventListener("click", (event) => {
    if (!siteHeader?.classList.contains("menu-open") || siteHeader.contains(event.target)) return;
    setMenuOpen(false);
  });

  /* Interactive Workbench */
  const presetPills = [...document.querySelectorAll("[data-preset]")];
  const wbTabs = [...document.querySelectorAll("[data-wb-tab]")];
  const wbPanels = [...document.querySelectorAll("[data-wb-panel]")];
  const wbQueryText = document.getElementById("wb-query-text");
  const wbStageText = document.getElementById("wb-stage-text");
  const wbStageNodes = [...document.querySelectorAll("#wb-stage-track [data-stage-idx]")];
  const wbRunBtn = document.getElementById("wb-run-btn");
  const wbJumpResults = document.getElementById("wb-jump-results");
  const wbResultsBody = document.getElementById("wb-results-body");
  const wbSelectionCount = document.getElementById("wb-selection-count");
  const wbSnippetSource = document.getElementById("wb-snippet-source");
  const wbSnippetMeta = document.getElementById("wb-snippet-meta");
  const wbSnippetBody = document.getElementById("wb-snippet-body");
  const sourceChips = [...document.querySelectorAll("[data-source-chip]")];

  function renderStage(stageIdx) {
    state.currentStage = stageIdx;
    const dict = currentDictionary();
    if (wbStageText) {
      wbStageText.textContent = dict.wb_stage_names[stageIdx] || dict.wb_stage_names[4];
    }
    wbStageNodes.forEach((node, idx) => {
      node.classList.remove("is-done", "is-current");
      if (stageIdx === 4 || idx < stageIdx) {
        node.classList.add("is-done");
      } else if (idx === stageIdx) {
        node.classList.add("is-current");
      }
    });
  }

  function runStageSimulation() {
    if (state.stageTimer) {
      window.clearInterval(state.stageTimer);
      state.stageTimer = null;
    }
    if (reducedMotionQuery.matches) {
      renderStage(4);
      return;
    }
    let idx = 0;
    renderStage(0);
    state.stageTimer = window.setInterval(() => {
      idx += 1;
      if (idx >= 4) {
        window.clearInterval(state.stageTimer);
        state.stageTimer = null;
        renderStage(4);
      } else {
        renderStage(idx);
      }
    }, 210);
  }

  function renderWorkbench() {
    const scenario = scenarios[state.preset]?.[state.lang] || scenarios.notes.en;
    const dict = currentDictionary();
    const checks = state.checkedState[state.preset] || [true, true, false];

    presetPills.forEach((pill) => {
      pill.classList.toggle("is-active", pill.dataset.preset === state.preset);
      pill.setAttribute("aria-pressed", String(pill.dataset.preset === state.preset));
    });

    if (wbQueryText) {
      wbQueryText.textContent = scenario.query;
      document.getElementById("example-question").textContent = scenario.query;
    }

    renderStage(state.currentStage);

    if (wbResultsBody) {
      wbResultsBody.replaceChildren();
      scenario.hits.forEach((hit, idx) => {
        const row = document.createElement("div");
        row.className = "live-results-row live-result-item";
        if (idx === state.selectedHitIndex) row.classList.add("is-selected-row");
        row.setAttribute("role", "button");
        row.setAttribute("tabindex", "0");

        const checkCell = document.createElement("span");
        checkCell.className = "wb-check-cell";
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.checked = Boolean(checks[idx]);
        checkbox.setAttribute("aria-label", hit.source);
        checkbox.addEventListener("click", (event) => {
          event.stopPropagation();
          checks[idx] = checkbox.checked;
          updateSelectionCounter(checks, scenario.hits.length, dict);
        });
        const rank = document.createElement("span");
        rank.textContent = `0${idx + 1}`;
        checkCell.append(checkbox, rank);

        const pageCell = document.createElement("span");
        pageCell.className = "wb-page-cell";
        const title = document.createElement("strong");
        title.textContent = hit.source;
        const badge = document.createElement("span");
        badge.className = "wb-source-tag";
        badge.textContent = hit.family;
        pageCell.append(title, badge);

        const reasonCell = document.createElement("span");
        reasonCell.textContent = hit.reason;

        const scoreCell = document.createElement("b");
        scoreCell.textContent = String(hit.score);

        row.append(checkCell, pageCell, reasonCell, scoreCell);

        const selectRow = () => {
          state.selectedHitIndex = idx;
          renderWorkbench();
        };
        row.addEventListener("click", selectRow);
        row.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            selectRow();
          }
        });

        wbResultsBody.appendChild(row);
      });
    }

    updateSelectionCounter(checks, scenario.hits.length, dict);

    const activeHit = scenario.hits[state.selectedHitIndex] || scenario.hits[0];
    if (activeHit) {
      if (wbSnippetSource) wbSnippetSource.textContent = activeHit.source;
      if (wbSnippetMeta) wbSnippetMeta.textContent = `${activeHit.family} · ${dict.wb_score_label} ${activeHit.score}`;
      if (wbSnippetBody) wbSnippetBody.textContent = activeHit.snippet;
    }
  }

  function updateSelectionCounter(checks, total, dict) {
    if (!wbSelectionCount) return;
    const selected = checks.filter(Boolean).length;
    wbSelectionCount.textContent = dict.wb_selection_tpl
      .replace("{selected}", String(selected))
      .replace("{total}", String(total));
  }

  function switchWorkbenchTab(tabName) {
    state.tab = tabName;
    wbTabs.forEach((btn) => {
      btn.setAttribute("aria-selected", String(btn.dataset.wbTab === tabName));
    });
    wbPanels.forEach((panel) => {
      panel.hidden = panel.dataset.wbPanel !== tabName;
    });
  }

  presetPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      state.preset = pill.dataset.preset;
      switchWorkbenchTab("results");
      state.selectedHitIndex = 0;
      renderWorkbench();
      runStageSimulation();
    });
  });

  wbTabs.forEach((tab, index) => {
    tab.addEventListener("click", () => switchWorkbenchTab(tab.dataset.wbTab));
    tab.addEventListener("keydown", (event) => {
      let nextIdx = null;
      if (event.key === "ArrowRight") nextIdx = (index + 1) % wbTabs.length;
      else if (event.key === "ArrowLeft") nextIdx = (index - 1 + wbTabs.length) % wbTabs.length;
      else if (event.key === "Home") nextIdx = 0;
      else if (event.key === "End") nextIdx = wbTabs.length - 1;
      if (nextIdx === null) return;
      event.preventDefault();
      wbTabs[nextIdx].focus();
      switchWorkbenchTab(wbTabs[nextIdx].dataset.wbTab);
    });
  });

  wbRunBtn?.addEventListener("click", () => {
    switchWorkbenchTab("query");
    runStageSimulation();
  });

  wbJumpResults?.addEventListener("click", () => {
    switchWorkbenchTab("results");
  });

  sourceChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const next = !chip.classList.contains("is-on");
      const activeCount = sourceChips.filter((c) => c.classList.contains("is-on")).length;
      if (!next && activeCount <= 1) return;
      chip.classList.toggle("is-on", next);
      chip.setAttribute("aria-pressed", String(next));
      const label = chip.textContent.replace(/^[✓○]\s*/, "");
      chip.textContent = `${next ? "✓" : "○"} ${label}`;
    });
  });

  /* MCP Terminal Switch & Copy */
  const mcpTabBtns = [...document.querySelectorAll("[data-mcp-tab]")];
  const mcpPanels = [...document.querySelectorAll("[data-mcp-panel]")];
  const mcpCopyBtn = document.getElementById("mcp-copy-btn");
  const MCP_SNIPPET = `{
  "mcpServers": {
    "caelune": {
      "command": "C:\\\\Apps\\\\Caelune\\\\Caelune-MCP.exe",
      "args": []
    }
  }
}`;

  mcpTabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.mcpTab;
      mcpTabBtns.forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mcpTab === target)));
      mcpPanels.forEach((p) => {
        p.hidden = p.dataset.mcpPanel !== target;
      });
    });
  });

  mcpCopyBtn?.addEventListener("click", async () => {
    const dict = currentDictionary();
    let copied = false;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(MCP_SNIPPET);
        copied = true;
      }
    } catch (_err) {
      copied = false;
    }
    if (!copied) {
      const textarea = document.createElement("textarea");
      textarea.value = MCP_SNIPPET;
      textarea.setAttribute("readonly", "");
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.appendChild(textarea);
      textarea.select();
      try {
        copied = document.execCommand("copy");
      } catch (_err) {
        copied = false;
      }
      textarea.remove();
    }
    if (copied) {
      mcpCopyBtn.textContent = dict.mcp_copied;
      window.setTimeout(() => {
        mcpCopyBtn.textContent = currentDictionary().mcp_copy;
      }, 1800);
    }
  });

  /* Sticky Hero Theme Sync & Parallax */
  const pageContent = document.querySelector(".page-content");
  const heroMotionRoot = document.querySelector(".hero-stage .hero");
  let headerFramePending = false;

  function syncHeaderTheme() {
    headerFramePending = false;
    if (!siteHeader || !pageContent) return;
    const contentTop = pageContent.getBoundingClientRect().top;
    const contentHasReachedHeader = contentTop <= siteHeader.offsetHeight + 12;
    siteHeader.classList.toggle("is-past-hero", contentHasReachedHeader);

    if (!heroMotionRoot) return;
    const progress = Math.max(0, Math.min(1, 1 - contentTop / window.innerHeight));
    const viewportFactor = window.innerWidth <= 700 ? 0.56 : 1;
    const motion = reducedMotionQuery.matches ? 0 : progress * viewportFactor;
    const baseScale = window.innerWidth <= 700 ? 1.02 : 1.012;

    heroMotionRoot.style.setProperty("--scene-x", `${(-4 * motion).toFixed(2)}px`);
    heroMotionRoot.style.setProperty("--scene-y", `${(-12 * motion).toFixed(2)}px`);
    heroMotionRoot.style.setProperty("--scene-scale", (baseScale + 0.018 * motion).toFixed(4));
  }

  function requestHeaderSync() {
    if (headerFramePending) return;
    headerFramePending = true;
    window.requestAnimationFrame(syncHeaderTheme);
  }

  window.addEventListener("scroll", requestHeaderSync, { passive: true });
  window.addEventListener("resize", requestHeaderSync);
  window.addEventListener("resize", () => {
    if (window.innerWidth > 700) setMenuOpen(false);
  });

  /* Scroll Reveal & Active Nav Link Tracking */
  const revealNodes = [...document.querySelectorAll(".reveal")];
  const navLinks = [...document.querySelectorAll(".site-nav a[href^='#']")];
  const trackedSections = navLinks
    .map((link) => document.querySelector(link.getAttribute("href")))
    .filter(Boolean);

  if ("IntersectionObserver" in window && !reducedMotionQuery.matches) {
    const revealObserver = new IntersectionObserver(
      (entries, observer) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        });
      },
      { rootMargin: "0px 0px -8% 0px", threshold: 0.05 }
    );
    revealNodes.forEach((node) => revealObserver.observe(node));
  } else {
    revealNodes.forEach((node) => node.classList.add("is-visible"));
  }

  if ("IntersectionObserver" in window && trackedSections.length) {
    const navObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          const id = `#${entry.target.id}`;
          navLinks.forEach((link) => {
            link.classList.toggle("is-active", link.getAttribute("href") === id);
          });
        });
      },
      { rootMargin: "-35% 0px -55% 0px" }
    );
    trackedSections.forEach((sec) => navObserver.observe(sec));
  }

  switchWorkbenchTab(state.tab);
  applyLanguage(preferredLanguage());
  syncHeaderTheme();
})();
