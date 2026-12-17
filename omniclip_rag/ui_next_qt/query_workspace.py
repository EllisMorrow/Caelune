from __future__ import annotations

import html
import json
import time
import logging
import subprocess
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from ..resource_pacing import notice_text
from ..clipboard import copy_text
from ..config import ensure_data_paths, normalize_vault_path
from ..service import OmniClipService
from ..ui_i18n import text, tooltip
from ..ui_shared import (
    count_enabled_page_filter_rules,
    query_progress_detail,
    query_progress_stage_label,
    render_query_limit_hint,
)
from ..vector_index import get_local_model_dir, is_local_model_ready
from ..ui_shared.query_helpers import label_context_sections
from . import local_history
from .reading_outline import ReadingOutline
from .result_views import ResultViews
from .query_table_model import QueryResultsTableModel, result_key
from .searchable_text_panel import SearchableTextPanel
from .theme import ThemeState, scaled
from ..query_subprocess import (
    get_resident_query_worker_manager,
    shutdown_resident_query_worker,
)
from .workers import MultiVaultQueryWorker, QueryTaskResult, QueryWorker

LOGGER = logging.getLogger(__name__)


class _SplitterFriendlyFrame(QtWidgets.QFrame):
    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(0, 0)


class QueryWorkspace(QtWidgets.QWidget):
    statusMessageChanged = QtCore.Signal(str)
    resultSummaryChanged = QtCore.Signal(str)
    pageBlocklistRequested = QtCore.Signal()
    sensitiveFilterRequested = QtCore.Signal()
    runtimeRepairRequested = QtCore.Signal()
    resultsRequested = QtCore.Signal()
    activityLogRequested = QtCore.Signal()

    def __init__(
        self,
        *,
        config,
        paths,
        language_code: str,
        theme: ThemeState,
        runtime_snapshot_provider: Callable[[], tuple[object, object]] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._paths = paths
        self._language_code = language_code
        self._theme = theme
        self._runtime_snapshot_provider = runtime_snapshot_provider
        self._shutting_down = False
        self._cancelling = False
        self._history_path = None
        self._en = language_code.startswith('en')
        self._clock = QtCore.QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._refresh_query_status_banner)
        self._copy_on_success = False
        self._busy = False
        self._external_blocked = False
        self._external_block_title = ''
        self._external_block_detail = ''
        self._query_last_completed_at = 0.0
        self._query_last_result_count = 0
        self._query_last_copied = False
        self._query_last_error = ''
        self._query_runtime_warnings: tuple[str, ...] = ()
        self._query_runtime_requirements: tuple[dict[str, object], ...] = ()
        self._query_progress_payload: dict[str, object] | None = None
        self._current_query_text = ''
        self._current_context = ''
        self._context_sections: list[dict[str, object]] = []
        self._context_hit_targets: dict[str, dict[str, int]] = {}
        self._programmatic_table_sync = False
        self._log_lines: list[str] = []
        self._log_groups = []
        self._task_number = 0
        self._activity_entries: list[tuple[str, bool]] = []
        self._runtime_details_open = False
        self._query_started_monotonic: float | None = None
        self._query_scoped_warnings: tuple[tuple[str, str], ...] = ()
        self._query_limit_recommendation: dict[str, object] | None = None
        self._worker: QtCore.QObject | None = None
        self._pending_query_splitter_state: bytes | None = None
        self._pending_results_splitter_state: bytes | None = None
        self._splitter_restore_queued = False
        self._splitter_state_applied = False
        self._search_controls_collapsed = False
        self._expanded_query_splitter_sizes: list[int] | None = None
        self._search_card_default_margins: tuple[int, int, int, int] | None = None
        self._search_card_default_spacing = 0

        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(12)

        self.query_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical, self)
        self.query_splitter.setChildrenCollapsible(True)
        self.query_splitter.setOpaqueResize(False)
        query_splitter_policy = self.query_splitter.sizePolicy()
        query_splitter_policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Policy.Expanding)
        query_splitter_policy.setVerticalPolicy(QtWidgets.QSizePolicy.Policy.Maximum)
        self.query_splitter.setSizePolicy(query_splitter_policy)
        root_layout.addWidget(self.query_splitter, 0, QtCore.Qt.AlignmentFlag.AlignTop)

        self._build_search_card()
        self._build_results_card()

        self.query_splitter.addWidget(self.search_card)
        self.query_splitter.setCollapsible(0, True)
        self.query_splitter.setStretchFactor(0, 1)
        self._configure_splitter_child(self.search_card)
        search_policy = self.search_card.sizePolicy()
        search_policy.setVerticalPolicy(QtWidgets.QSizePolicy.Policy.Preferred)
        self.search_card.setSizePolicy(search_policy)
        self.results_card.setVisible(False)
        self.activity_log_page.setVisible(False)
        self._refresh_splitter_handles()
        root_layout.addStretch(1)

        self._compact_results()
        self._apply_initial_values()
        self._refresh_page_blocklist_summary()
        self._refresh_query_limit_hint()
        self._refresh_context_selection_summary()
        self._refresh_page_sort_button()
        self._refresh_query_status_banner()
        self._append_log(self._tr('status_ready'))
        self.resultSummaryChanged.emit(self._tr('result_empty'))
        self.statusMessageChanged.emit(self._tr('status_ready'))

    def _tr(self, key: str, **kwargs) -> str:
        return text(self._language_code, key, **kwargs)

    def _tip(self, key: str, **kwargs) -> str:
        return tooltip(self._language_code, key, **kwargs)

    def _build_search_card(self) -> None:
        self.search_card, self.search_card_layout, self.search_header_widget, search_header = self._create_card(
            self._tr('search_title'),
            self._tr('search_subtitle'),
        )
        self.search_card.setObjectName('SearchCard')
        self.search_card_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self._search_card_default_margins = self.search_card_layout.getContentsMargins()
        self._search_card_default_spacing = self.search_card_layout.spacing()

        self.query_status_banner = QtWidgets.QFrame(self.search_card)
        self.query_status_banner.setObjectName('QueryStatusBanner')
        self.query_status_banner.setProperty('mode', 'idle')
        banner_layout = QtWidgets.QVBoxLayout(self.query_status_banner)
        banner_layout.setContentsMargins(12, 8, 12, 8)
        banner_layout.setSpacing(4)
        self.query_status_title = QtWidgets.QLabel(self._tr('query_status_idle_title'), self.query_status_banner)
        self.query_status_title.setObjectName('QueryStatusTitle')
        self.query_status_title.setProperty('mode', 'idle')
        self.query_status_title.setWordWrap(True)
        banner_layout.addWidget(self.query_status_title)
        self.query_status_detail = QtWidgets.QLabel(self._tr('query_status_idle_detail'), self.query_status_banner)
        self.query_status_detail.setObjectName('QueryStatusDetail')
        self.query_status_detail.setProperty('mode', 'idle')
        self.query_status_detail.setWordWrap(True)
        banner_layout.addWidget(self.query_status_detail)
        search_header.addWidget(self.query_status_banner, 0, QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignTop)

        self.query_hint_label = QtWidgets.QLabel(self._tr('query_hint'), self.search_card)
        self.query_hint_label.setProperty('role', 'guide')
        self.query_hint_label.setWordWrap(True)
        self.query_hint_label.setText('Enter · Search    Ctrl+Enter · Search and copy    Ctrl+K · Focus    Ctrl+Shift+C · Copy context' if self._en
                                      else 'Enter 查询    Ctrl+Enter 查询并复制    Ctrl+K 聚焦输入框    Ctrl+Shift+C 复制上下文')
        self.search_card_layout.addWidget(self.query_hint_label)

        self.query_progress_panel = QtWidgets.QFrame(self.search_card)
        self.query_progress_panel.setObjectName('QueryStatusBanner')
        self.query_progress_panel.setProperty('mode', 'running')
        progress_layout = QtWidgets.QVBoxLayout(self.query_progress_panel)
        progress_layout.setContentsMargins(
            scaled(self._theme, 12, minimum=10),
            scaled(self._theme, 8, minimum=6),
            scaled(self._theme, 12, minimum=10),
            scaled(self._theme, 8, minimum=6),
        )
        progress_layout.setSpacing(scaled(self._theme, 6, minimum=4))
        progress_top = QtWidgets.QHBoxLayout()
        progress_top.setContentsMargins(0, 0, 0, 0)
        progress_top.setSpacing(scaled(self._theme, 8, minimum=6))
        self.query_progress_title = QtWidgets.QLabel('', self.query_progress_panel)
        self.query_progress_title.setObjectName('QueryStatusTitle')
        self.query_progress_title.setProperty('mode', 'running')
        progress_top.addWidget(self.query_progress_title, 1)
        self.query_progress_elapsed = QtWidgets.QLabel('', self.query_progress_panel)
        self.query_progress_elapsed.setObjectName('QueryStatusDetail')
        self.query_progress_elapsed.setProperty('mode', 'running')
        progress_top.addWidget(self.query_progress_elapsed, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        progress_layout.addLayout(progress_top)
        self.query_progress_bar = QtWidgets.QProgressBar(self.query_progress_panel)
        self.query_progress_bar.setObjectName('QueryProgressBar')
        self.query_progress_bar.setTextVisible(False)
        self.query_progress_bar.setRange(0, 100)
        progress_layout.addWidget(self.query_progress_bar)
        self.query_progress_detail = QtWidgets.QLabel('', self.query_progress_panel)
        self.query_progress_detail.setObjectName('QueryStatusDetail')
        self.query_progress_detail.setProperty('mode', 'running')
        self.query_progress_detail.setWordWrap(True)
        progress_layout.addWidget(self.query_progress_detail)
        self.query_progress_panel.hide()
        self.search_card_layout.addWidget(self.query_progress_panel)

        self.query_row_host = QtWidgets.QWidget(self.search_card)
        self.query_row_host.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        query_row = QtWidgets.QHBoxLayout(self.query_row_host)
        self.query_row_layout = query_row
        query_row.setContentsMargins(0, 0, 0, 0)
        query_row.setSpacing(10)
        self.search_card_layout.insertWidget(1, self.query_row_host)

        self.query_edit = QtWidgets.QLineEdit(self.search_card)
        self.query_edit.setObjectName('QueryInput')
        self.query_edit.setClearButtonEnabled(True)
        self.query_edit.setToolTip(self._tip('query'))
        self.query_edit.returnPressed.connect(self.search)
        self.query_edit.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.query_edit.customContextMenuRequested.connect(self._query_menu)
        query_row.addWidget(self.query_edit, 1)

        self.search_button = QtWidgets.QPushButton(self._tr('search_button'), self.search_card)
        self.search_button.setToolTip(self._tip('search'))
        self._set_button_variant(self.search_button, 'primary')
        self.search_button.clicked.connect(self.search)
        query_row.addWidget(self.search_button)

        self.query_status_button = QtWidgets.QPushButton(self._tr('query_status_chip_idle'), self.search_card)
        self.query_status_button.setObjectName('QueryStatusButton')
        self.query_status_button.setProperty('mode', 'idle')
        self.query_status_button.setEnabled(False)
        self.query_status_button.clicked.connect(self.resultsRequested.emit)
        self.query_status_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
        self.query_status_button.setMinimumWidth(scaled(self._theme, 92, minimum=84))
        self._set_button_variant(self.query_status_button, 'secondary')
        query_row.addWidget(self.query_status_button)
        self.cancel_query_button = QtWidgets.QPushButton('Cancel' if self._en else '取消查询')
        self._set_button_variant(self.cancel_query_button, 'danger')
        self.cancel_query_button.hide()
        self.cancel_query_button.clicked.connect(self.cancel_query)
        query_row.addWidget(self.cancel_query_button)
        self.history_button = QtWidgets.QPushButton('History' if self._en else '历史')
        self._set_button_variant(self.history_button, 'secondary')
        self.history_button.clicked.connect(lambda: local_history.show_history(self))
        query_row.addWidget(self.history_button)

        self.search_controls_toggle_button = QtWidgets.QPushButton(self._tr('search_controls_collapse'), self.search_card)
        self.search_controls_toggle_button.setToolTip(self._tip('search'))
        self._set_button_variant(self.search_controls_toggle_button, 'ghost')
        self.search_controls_toggle_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
        self.search_controls_toggle_button.clicked.connect(self._toggle_search_controls_collapsed)
        query_row.addWidget(self.search_controls_toggle_button)

        self.search_copy_button = QtWidgets.QPushButton(self._tr('search_copy_button'), self.search_card)
        self.search_copy_button.setToolTip(self._tip('search_copy'))
        self._set_button_variant(self.search_copy_button, 'primary')
        self.search_copy_button.clicked.connect(self.search_and_copy)
        self.search_copy_button.hide()
        self.query_edit.setPlaceholderText(self._tr('query_hint'))
        self.query_edit.setToolTip(self.query_edit.toolTip() + ('\nCtrl+Enter · ' + self.search_copy_button.text()))


        self.copy_context_button = QtWidgets.QPushButton(self._tr('copy_context_button'), self.search_card)
        self.copy_context_button.setToolTip(f"{self._tip('copy_context')}\nCtrl+Shift+C".strip())
        self._set_button_variant(self.copy_context_button, 'secondary')
        self.copy_context_button.clicked.connect(self.copy_current_context)
        self.copy_context_button.setEnabled(False)

        self.search_details_widget = QtWidgets.QWidget(self.search_card)
        search_details_layout = QtWidgets.QVBoxLayout(self.search_details_widget)
        search_details_layout.setContentsMargins(0, 0, 0, 0)
        search_details_layout.setSpacing(10)
        self.search_card_layout.addWidget(self.search_details_widget)

        self.meta_widget = QtWidgets.QWidget(self.search_details_widget)
        meta_row = QtWidgets.QHBoxLayout(self.meta_widget)
        self.meta_row_layout = meta_row
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(6)
        search_details_layout.addWidget(self.meta_widget)

        self.threshold_label = QtWidgets.QLabel(self._tr('score_threshold_label'), self.search_card)
        self.threshold_label.setProperty('role', 'muted')
        meta_row.addWidget(self.threshold_label)
        self.threshold_edit = QtWidgets.QLineEdit(self.search_card)
        self.threshold_edit.setToolTip(self._tip('score_threshold'))
        self.threshold_edit.setFixedWidth(scaled(self._theme, 96, minimum=84))
        meta_row.addWidget(self.threshold_edit)

        meta_row.addSpacing(scaled(self._theme, 14, minimum=10))
        self.limit_label = QtWidgets.QLabel(self._tr('limit_label'), self.search_card)
        self.limit_label.setProperty('role', 'muted')
        meta_row.addWidget(self.limit_label)
        self.limit_edit = QtWidgets.QLineEdit(self.search_card)
        self.limit_edit.setToolTip(self._tip('limit'))
        self.limit_edit.setFixedWidth(scaled(self._theme, 96, minimum=84))
        meta_row.addWidget(self.limit_edit)
        meta_row.addStretch(1)

        self.query_limit_hint_label = QtWidgets.QLabel(self.search_card)
        self.query_limit_hint_label.setProperty('role', 'muted')
        self.query_limit_hint_label.setWordWrap(True)
        search_details_layout.addWidget(self.query_limit_hint_label)
        self.query_scope_label = QtWidgets.QLabel(self.search_card)
        self.query_scope_label.setProperty('role', 'muted')
        self.query_scope_label.setWordWrap(True)
        self.query_scope_label.setWordWrap(True)
        search_details_layout.addWidget(self.query_scope_label)

        self.source_widget = QtWidgets.QWidget(self.search_details_widget)
        source_row = QtWidgets.QHBoxLayout(self.source_widget)
        source_row.setContentsMargins(0, 0, 0, 0)
        source_row.setSpacing(10)
        search_details_layout.addWidget(self.source_widget)

        source_label = QtWidgets.QLabel(self._tr('query_source_filters_label'), self.search_card)
        source_label.setProperty('role', 'muted')
        source_row.addWidget(source_label)

        self.source_markdown_check = QtWidgets.QCheckBox(self._tr('query_source_markdown'), self.search_card)
        self.source_pdf_check = QtWidgets.QCheckBox(self._tr('query_source_pdf'), self.search_card)
        self.source_tika_check = QtWidgets.QCheckBox(self._tr('query_source_tika'), self.search_card)
        self.source_markdown_check.setToolTip(self._tip('query_source_markdown'))
        self.source_pdf_check.setToolTip(self._tip('query_source_pdf'))
        self.source_tika_check.setToolTip(self._tip('query_source_tika'))
        for widget in (self.source_markdown_check, self.source_pdf_check, self.source_tika_check):
            source_row.addWidget(widget)
        source_row.addStretch(1)

        self.query_runtime_hint_label = QtWidgets.QLabel(self.search_card)
        self.query_runtime_hint_label.setProperty('role', 'muted')
        self.query_runtime_hint_label.setWordWrap(True)
        self.query_runtime_hint_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.query_runtime_hint_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextBrowserInteraction)
        self.query_runtime_hint_label.setOpenExternalLinks(False)
        self.query_runtime_hint_label.linkActivated.connect(self._handle_runtime_hint_link)
        self.query_runtime_hint_label.setVisible(False)
        search_details_layout.addWidget(self.query_runtime_hint_label)

    def _build_results_card(self) -> None:
        self.results_card, results_layout, _results_header_widget, results_header = self._create_card(
            self._tr('results_title'),
            self._tr('results_subtitle'),
        )
        self.results_card.setObjectName('ResultsCard')
        self.results_header_widget = _results_header_widget

        results_actions = QtWidgets.QHBoxLayout()
        results_actions.setSpacing(8)
        results_header.addLayout(results_actions)

        self.page_blocklist_button = QtWidgets.QPushButton(self._tr('page_blocklist_button'), self.results_card)
        self.page_blocklist_button.setToolTip(self._tip('page_blocklist'))
        self._set_button_variant(self.page_blocklist_button, 'secondary')
        self.page_blocklist_button.clicked.connect(self.pageBlocklistRequested.emit)
        results_actions.addWidget(self.page_blocklist_button)

        self.sensitive_filter_button = QtWidgets.QPushButton(self._tr('sensitive_filter_button'), self.results_card)
        self.sensitive_filter_button.setToolTip(self._tip('sensitive_filter'))
        self._set_button_variant(self.sensitive_filter_button, 'secondary')
        self.sensitive_filter_button.clicked.connect(self.sensitiveFilterRequested.emit)
        results_actions.addWidget(self.sensitive_filter_button)
        self.last_question = QtWidgets.QLabel()
        self.last_question.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.last_question.setProperty('role', 'guide')
        self.last_question.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred)
        self.last_question.hide()
        results_layout.addWidget(self.last_question)

        toolbar = QtWidgets.QHBoxLayout()
        toolbar.setSpacing(10)
        self.results_toolbar = QtWidgets.QWidget()
        toolbar.setContentsMargins(0, 0, 0, 0)
        self.results_toolbar.setLayout(toolbar)
        results_layout.addWidget(self.results_toolbar)

        self.context_toggle_button = QtWidgets.QPushButton(self._tr('context_select_all'), self.results_card)
        self.context_toggle_button.setToolTip(self._tip('context_select_toggle'))
        self._set_button_variant(self.context_toggle_button, 'secondary')
        self.context_toggle_button.clicked.connect(self.toggle_all_context_rows)
        toolbar.addWidget(self.context_toggle_button)

        self.page_sort_button = QtWidgets.QPushButton(self._tr('page_sort_button'), self.results_card)
        self.page_sort_button.setToolTip(self._tip('page_sort'))
        self._set_button_variant(self.page_sort_button, 'secondary')
        self.page_sort_button.clicked.connect(self.toggle_page_sort)
        toolbar.addWidget(self.page_sort_button)

        self.page_blocklist_summary_label = QtWidgets.QLabel(self.results_card)
        self.page_blocklist_summary_label.setProperty('role', 'muted')
        toolbar.addWidget(self.page_blocklist_summary_label)

        self.context_selection_label = QtWidgets.QLabel(self.results_card)
        self.context_selection_label.setProperty('role', 'muted')
        toolbar.addWidget(self.context_selection_label, 1)
        toolbar.addStretch(1)

        self.results_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical, self.results_card)
        self.results_splitter.setChildrenCollapsible(True)
        self.results_splitter.setOpaqueResize(False)
        results_layout.addWidget(self.results_splitter, 1)

        table_host = QtWidgets.QWidget(self.results_card)
        table_layout = QtWidgets.QVBoxLayout(table_host)
        table_layout.setContentsMargins(0, 0, 0, 0)
        table_layout.setSpacing(0)
        self.results_model = QueryResultsTableModel(self._tr, table_host)
        self.results_model.selectionChanged.connect(self._on_context_selection_changed)
        self.results_model.orderingChanged.connect(self._on_results_ordering_changed)
        self.table_view = QtWidgets.QTableView(table_host)
        self.table_view.setObjectName('ResultsTable')
        self.table_view.setModel(self.results_model)
        self.table_view.setAlternatingRowColors(True)
        self.table_view.setShowGrid(False)
        self.table_view.setWordWrap(False)
        self.table_view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_view.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table_view.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_view.setSortingEnabled(False)
        self.table_view.verticalHeader().setVisible(False)
        self.table_view.verticalHeader().setDefaultSectionSize(scaled(self._theme, 40, minimum=34))
        self.table_view.horizontalHeader().setMinimumHeight(scaled(self._theme, 38, minimum=34))
        self.table_view.horizontalHeader().sectionClicked.connect(self._sort_by_column)
        self.table_view.clicked.connect(self._handle_table_clicked)
        self.table_view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.table_view.customContextMenuRequested.connect(self._show_result_menu)
        self.table_view.selectionModel().selectionChanged.connect(self._on_table_selection_changed)
        self.table_view.setMinimumHeight(0)
        self.views = ResultViews(self)
        self.more_results = QtWidgets.QPushButton('More' if self._en else '更多')
        self.more_results.clicked.connect(self._show_more_results)
        self.views.layout().addWidget(self.more_results)
        table_layout.addWidget(self.views)
        table_layout.addWidget(self.table_view)

        details_host = QtWidgets.QWidget(self.results_card)
        details_layout = QtWidgets.QVBoxLayout(details_host)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.setSpacing(0)
        self.detail_tabs = QtWidgets.QTabWidget(details_host)
        self.detail_tabs.setObjectName('DetailTabs')
        self.detail_tabs.tabBar().setObjectName('SecondaryTabBar')
        self.detail_tabs.setMinimumHeight(0)
        details_layout.addWidget(self.detail_tabs)
        self.focus_reader = QtWidgets.QPushButton(self._tr('focus_reader'), self.detail_tabs)
        self.focus_reader.setCheckable(True)
        self._reader_layout: bytes | None = None
        self.focus_reader.toggled.connect(self._toggle_reader_focus)
        self.detail_tabs.setCornerWidget(self.focus_reader)
        self.exit_focus = QtGui.QShortcut(QtGui.QKeySequence('Esc'), self.detail_tabs)
        self.exit_focus.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.exit_focus.setEnabled(False)
        self.exit_focus.activated.connect(lambda: self.focus_reader.setChecked(False))

        self.preview_panel = SearchableTextPanel(empty_text=self._tr('preview_empty'), theme=self._theme, tr=self._tr, parent=details_host)
        self.preview_panel.search_edit.setToolTip(self._tip('text_search_entry'))
        self.preview_panel.search_button.setToolTip(self._tip('text_search_button'))
        self.preview_panel.next_button.setToolTip(self._tip('text_search_next'))
        self.context_panel = SearchableTextPanel(empty_text=self._tr('context_empty'), theme=self._theme, tr=self._tr, parent=details_host)
        self.context_panel.search_edit.setToolTip(self._tip('text_search_entry'))
        self.context_panel.search_button.setToolTip(self._tip('text_search_button'))
        self.context_panel.next_button.setToolTip(self._tip('text_search_next'))
        self.activity_log_page, activity_layout, _activity_header_widget, _activity_header = self._create_card(
            self._tr('activity_log_title'),
            self._tr('activity_log_subtitle'),
        )
        self.activity_log_page.setObjectName('ActivityLogCard')
        self.log_panel = SearchableTextPanel(
            empty_text=self._tr('log_empty'), log=True,
            theme=self._theme,
            tr=self._tr,
            parent=self.activity_log_page,
        )
        self.log_panel.search_edit.setToolTip(self._tip('text_search_entry'))
        self.log_panel.search_button.setToolTip(self._tip('text_search_button'))
        self.log_panel.next_button.setToolTip(self._tip('text_search_next'))
        self.log_panel.text_edit.setMaximumBlockCount(4000)
        self.log_panel.enable_timestamps()
        self.log_panel.set_header_visible(True)
        self.log_diagnostics = QtWidgets.QCheckBox(self._tr('activity_show_diagnostics'), self.log_panel)
        self.log_diagnostics.toggled.connect(self._refresh_activity_display)
        self.log_panel.header_layout.addWidget(self.log_diagnostics)
        self.log_copy_raw = QtWidgets.QPushButton(self._tr('activity_copy_raw'), self.log_panel)
        self.log_copy_raw.hide()
        self.log_copy_raw.setEnabled(False)
        self.log_copy_raw.clicked.connect(self._copy_raw_diagnostics)
        self.log_diagnostics.toggled.connect(self.log_copy_raw.setVisible)
        en = self._language_code.startswith('en')
        self.log_copy_safe = QtWidgets.QPushButton('Copy safe summary' if en else '复制脱敏摘要', self.log_panel)
        self.log_copy_safe.setToolTip('Counts and devices only' if en else '仅复制查询计数和设备类型，不含原文、路径和查询词。')
        self.log_copy_safe.clicked.connect(self._copy_safe_diagnostics)
        self.log_copy_safe.hide()
        self.log_diagnostics.toggled.connect(self.log_copy_safe.setVisible)
        self.log_panel.header_layout.addWidget(self.log_copy_safe)
        self.log_panel.header_layout.addWidget(self.log_copy_raw)
        self.log_filter = QtWidgets.QComboBox()
        self.log_filter.addItems(['All', 'Queries', 'Background', 'Warnings / errors'] if self._en else
                                 ['全部活动', '查询', '后台任务', '警告与错误'])
        self.log_filter.currentIndexChanged.connect(self._refresh_activity_display)
        self.log_panel.header_layout.addWidget(self.log_filter)
        self.follow = QtWidgets.QCheckBox('Follow' if self._en else '自动跟随')
        self.follow.setChecked(True)
        self.log_panel.header_layout.addWidget(self.follow)
        self.follow.toggled.connect(self._refresh_activity_display)
        self.copy_event = QtWidgets.QPushButton('Copy task' if self._en else '复制所在任务')
        self.copy_event.clicked.connect(self._copy_activity_task)
        self.log_panel.header_layout.addWidget(self.copy_event)
        self.log_panel.header_layout.addStretch(1)
        activity_layout.addWidget(self.log_panel, 1)
        for panel in (self.preview_panel, self.context_panel):
            panel.enable_reading_tools()
        self.preview_panel.populate_context_menu = self._add_selected_source_actions
        self.preview_panel.add_footer_action(self._tr('reader_previous'), lambda: self._step_preview(-1))
        self.preview_panel.add_footer_action(self._tr('reader_next'), lambda: self._step_preview(1))
        self.context_panel.add_footer_action(self._tr('reader_previous'), lambda: self._step_context(-1))
        self.context_panel.add_footer_action(self._tr('reader_next'), lambda: self._step_context(1))
        self.context_panel.set_header_visible(True)
        self.context_jump_combo = QtWidgets.QComboBox(self.context_panel.header_widget)
        self.context_jump_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.context_jump_combo.setMinimumContentsLength(16)
        self.context_jump_combo.setEditable(True)
        self.context_jump_combo.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        completer = self.context_jump_combo.completer()
        completer.setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)
        completer.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
        self.context_jump_combo.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.context_jump_combo.setToolTip(self._tip('context_jump'))
        self.context_jump_combo.currentIndexChanged.connect(self._jump_to_context_index)
        self.context_jump_combo.activated.connect(self._jump_to_context_index)
        self.context_panel.header_layout.addWidget(self.context_jump_combo, 2)
        self.context_panel.header_layout.addStretch(1)
        self.context_jump_summary_label = QtWidgets.QLabel(self._tr('context_jump_summary_empty'), self.context_panel.header_widget)
        self.context_jump_summary_label.setProperty('role', 'muted')
        self.context_panel.header_layout.addWidget(self.context_jump_summary_label)

        self.outline = ReadingOutline(self.context_panel, self._en)
        self.context_panel.header_layout.addWidget(self.copy_context_button)
        self.copy_context_button.show()
        for panel in (self.context_panel, self.preview_panel):
            panel.add_reading_switch(self._en)
        self.detail_tabs.addTab(self.preview_panel, self._tr('tab_preview'))
        self.detail_tabs.addTab(self.context_panel, self._tr('tab_context'))

        self.results_splitter.addWidget(table_host)
        self.results_splitter.addWidget(details_host)
        self.results_splitter.setCollapsible(0, True)
        self.results_splitter.setCollapsible(1, True)
        self.results_splitter.setStretchFactor(0, 1)
        self.results_splitter.setStretchFactor(1, 1)
        self._configure_splitter_child(table_host)
        self._configure_splitter_child(details_host)
        self._refresh_results_columns()
        self._refresh_splitter_handles()

    def _show_more_results(self):
        menu = QtWidgets.QMenu(self.more_results)
        menu.addSection(self.context_selection_label.text())
        for button in (self.context_toggle_button, self.page_sort_button, self.page_blocklist_button, self.sensitive_filter_button):
            action = menu.addAction(button.text())
            action.setEnabled(button.isEnabled())
            action.triggered.connect(button.click)
        menu.addSection(self.page_blocklist_summary_label.text())
        menu.exec(self.more_results.mapToGlobal(self.more_results.rect().bottomLeft()))
        menu.deleteLater()

    def _compact_results(self):
        large = self._theme.scale_percent >= 150
        focused = self.focus_reader.isChecked()
        self.results_header_widget.setVisible(not large and not focused)
        self.results_toolbar.setVisible(not large and not focused)
        self.more_results.setVisible(large)
        for panel in (self.preview_panel, self.context_panel):
            panel.compact_footer(large, self._en)

    def _create_card(
        self,
        title: str,
        subtitle: str,
    ) -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout, QtWidgets.QWidget, QtWidgets.QHBoxLayout]:
        card = _SplitterFriendlyFrame(self)
        card.setProperty('card', True)
        layout = QtWidgets.QVBoxLayout(card)
        margin = scaled(self._theme, 14, minimum=10)
        layout.setContentsMargins(margin, margin, margin, margin)
        layout.setSpacing(10)

        header = QtWidgets.QWidget(card)
        header_layout = QtWidgets.QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(10)
        layout.addWidget(header)

        title_layout = QtWidgets.QVBoxLayout()
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(6)
        header_layout.addLayout(title_layout, 1)

        title_label = QtWidgets.QLabel(title, header)
        title_label.setProperty('role', 'cardTitle')
        title_layout.addWidget(title_label)

        subtitle_label = QtWidgets.QLabel(subtitle, header)
        subtitle_label.setProperty('role', 'subtitle')
        subtitle_label.setWordWrap(True)
        title_layout.addWidget(subtitle_label)

        return card, layout, header, header_layout

    def _set_button_variant(self, button: QtWidgets.QPushButton, variant: str) -> None:
        button.setProperty('variant', variant)
        style = button.style()
        style.unpolish(button)
        style.polish(button)
        button.update()

    def _configure_splitter_child(self, widget: QtWidgets.QWidget) -> None:
        widget.setMinimumSize(0, 0)
        widget.setMaximumSize(16777215, 16777215)
        policy = widget.sizePolicy()
        policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Policy.Expanding)
        policy.setVerticalPolicy(QtWidgets.QSizePolicy.Policy.Ignored)
        widget.setSizePolicy(policy)

    def _refresh_splitter_handles(self) -> None:
        handle_width = max(scaled(self._theme, 10, minimum=8), 8)
        for splitter in (self.query_splitter, self.results_splitter):
            splitter.setHandleWidth(handle_width)
            try:
                splitter.handle(1).setCursor(QtCore.Qt.CursorShape.SplitVCursor)
            except Exception:
                continue

    def _apply_initial_values(self) -> None:
        self.limit_edit.setText(str(int(getattr(self._config, 'query_limit', 15) or 15)))
        threshold = float(getattr(self._config, 'query_score_threshold', 35.0) or 35.0)
        self.threshold_edit.setText(str(int(threshold)) if threshold.is_integer() else str(threshold))
        self.source_markdown_check.setChecked(True)
        self.source_pdf_check.setChecked(True)
        self.source_tika_check.setChecked(True)
        self._query_runtime_warnings = ()
        self._query_scoped_warnings = ()
        self._query_runtime_requirements = ()
        self._search_controls_collapsed = bool(getattr(self._config, 'qt_query_controls_collapsed', False))
        self._refresh_query_runtime_hint()
        self._apply_search_controls_collapsed()
        self.preview_panel.set_text(self._tr('preview_empty'))
        self.context_panel.set_text(self._tr('context_empty'))
        self.log_panel.set_text(self._tr('log_empty'))
        self._refresh_query_scope_label()

    def default_query_splitter_sizes(self) -> list[int]:
        return [max(scaled(self._theme, 760, minimum=520), 520)]

    def default_results_splitter_sizes(self) -> list[int]:
        return [max(scaled(self._theme, 340, minimum=220), 220), max(scaled(self._theme, 360, minimum=220), 220)]

    def restore_splitter_states(self, *, query_state: bytes | None, results_state: bytes | None) -> None:
        self._pending_query_splitter_state = query_state
        self._pending_results_splitter_state = results_state
        self._schedule_splitter_restore()

    def _schedule_splitter_restore(self) -> None:
        if self._splitter_restore_queued:
            return
        self._splitter_restore_queued = True
        QtCore.QTimer.singleShot(0, self._apply_pending_splitter_states)

    def _apply_pending_splitter_states(self) -> None:
        self._splitter_restore_queued = False
        query_state = self._pending_query_splitter_state
        results_state = self._pending_results_splitter_state
        self._pending_query_splitter_state = None
        self._pending_results_splitter_state = None
        restored_query = False
        restored_results = False
        if query_state:
            restored_query = self.query_splitter.restoreState(QtCore.QByteArray(query_state))
        if results_state:
            restored_results = self.results_splitter.restoreState(QtCore.QByteArray(results_state))
        if not restored_query or min(self.query_splitter.sizes() or [0]) <= 0:
            self.query_splitter.setSizes(self.default_query_splitter_sizes())
        if not restored_results or min(self.results_splitter.sizes() or [0]) <= 0:
            self.results_splitter.setSizes(self.default_results_splitter_sizes())
        self._splitter_state_applied = True
        QtCore.QTimer.singleShot(0, lambda: self._apply_query_splitter_compaction(collapsed=self._search_controls_collapsed))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_search_controls_collapsed()
        if not self._splitter_state_applied or self._pending_query_splitter_state is not None or self._pending_results_splitter_state is not None:
            self._schedule_splitter_restore()

    def query_splitter_state(self) -> bytes:
        return bytes(self.query_splitter.saveState())

    def results_splitter_state(self) -> bytes:
        return self._reader_layout or bytes(self.results_splitter.saveState())

    def update_runtime(self, *, config, paths) -> None:
        if self._paths.root != paths.root:
            label = 'Active workspace' if self._en else '已切换工作区'
            self.append_external_log(f'{label} · {config.vault_path}')
        self._config = config
        self._paths = paths
        get_resident_query_worker_manager().invalidate_for_config(config)
        self.clear_runtime_feedback()
        self._refresh_page_blocklist_summary()
        self._refresh_query_limit_hint()
        self._refresh_query_scope_label()

    def clear_runtime_feedback(self) -> None:
        self._query_runtime_warnings = ()
        self._query_scoped_warnings = ()
        self._query_runtime_requirements = ()
        self._refresh_query_runtime_hint()

    def set_runtime_snapshot_provider(self, provider: Callable[[], tuple[object, object]] | None) -> None:
        self._runtime_snapshot_provider = provider

    def update_theme(self, theme: ThemeState) -> None:
        self._theme = theme
        self.preview_panel.set_theme(theme)
        self.context_panel.set_theme(theme)
        self.log_panel.set_theme(theme)
        self._compact_results()
        self.views.apply_mode()
        self._refresh_results_columns()
        self._refresh_splitter_handles()
        self._apply_search_controls_collapsed()
        if min(self.query_splitter.sizes() or [0]) <= 0 or min(self.results_splitter.sizes() or [0]) <= 0:
            self._splitter_state_applied = False
            self._schedule_splitter_restore()

    def snapshot_view_state(self) -> dict[str, object]:
        return {
            'query_text': self.query_edit.text(),
            'threshold_text': self.threshold_edit.text(),
            'limit_text': self.limit_edit.text(),
            'source_markdown_checked': self.source_markdown_check.isChecked(),
            'source_pdf_checked': self.source_pdf_check.isChecked(),
            'source_tika_checked': self.source_tika_check.isChecked(),
            'detail_tab_index': self.detail_tabs.currentIndex(),
            'search_controls_collapsed': self._search_controls_collapsed,
            'query_splitter_state': self.query_splitter_state(),
            'results_splitter_state': self.results_splitter_state(),
            'hits': self.results_model.hits(),
            'selected_chunk_ids': [result_key(hit) for hit in self.results_model.selected_hits()],
            'selected_chunk_id': self._selected_chunk_id(),
            'completed_at': self._query_last_completed_at,
            'current_query_text': self._current_query_text,
            'query_runtime_warnings': list(self._query_runtime_warnings),
            'query_runtime_requirements': [dict(item) for item in self._query_runtime_requirements],
            'log_lines': list(self._log_lines),
            'log_groups': list(self._log_groups),
            'task_number': self._task_number,
            'activity_entries': list(self._activity_entries),
            'query_scoped_warnings': self._query_scoped_warnings,
            'external_blocked': self._external_blocked,
            'external_block_title': self._external_block_title,
            'external_block_detail': self._external_block_detail,
        }

    def restore_view_state(self, state: dict[str, object] | None) -> None:
        payload = dict(state or {})
        self.query_edit.setText(str(payload.get('query_text') or ''))
        self.threshold_edit.setText(str(payload.get('threshold_text') or self.threshold_edit.text()))
        self.limit_edit.setText(str(payload.get('limit_text') or self.limit_edit.text()))
        self.source_markdown_check.setChecked(bool(payload.get('source_markdown_checked', True)))
        self.source_pdf_check.setChecked(bool(payload.get('source_pdf_checked', True)))
        self.source_tika_check.setChecked(bool(payload.get('source_tika_checked', True)))
        self._search_controls_collapsed = bool(payload.get('search_controls_collapsed', getattr(self._config, 'qt_query_controls_collapsed', False)))
        query_state = payload.get('query_splitter_state')
        results_state = payload.get('results_splitter_state')
        if isinstance(query_state, (bytes, bytearray)) or isinstance(results_state, (bytes, bytearray)):
            self.restore_splitter_states(
                query_state=bytes(query_state) if isinstance(query_state, (bytes, bytearray)) else None,
                results_state=bytes(results_state) if isinstance(results_state, (bytes, bytearray)) else None,
            )
        hits = list(payload.get('hits') or [])
        self._query_runtime_warnings = tuple(str(item).strip() for item in (payload.get('query_runtime_warnings') or []) if str(item).strip())
        self._query_runtime_requirements = tuple(
            dict(item)
            for item in (payload.get('query_runtime_requirements') or [])
            if isinstance(item, dict)
        )
        self._query_scoped_warnings = tuple(tuple(item) for item in payload.get('query_scoped_warnings', ()))
        self._refresh_query_runtime_hint()
        self._query_last_completed_at = float(payload.get('completed_at') or 0)
        self._query_last_result_count = len(hits)
        if hits:
            self.results_model.set_results(hits)
            self.results_model.set_selected_chunk_ids(payload.get('selected_chunk_ids') or [])
            self._current_query_text = str(payload.get('current_query_text') or '')
            self._restore_selection_by_chunk_id(str(payload.get('selected_chunk_id') or ''))
            self._rebuild_context_view()
        else:
            self.results_model.clear()
            self._current_query_text = ''
            self.preview_panel.set_text(self._tr('preview_empty'))
            self.context_panel.set_text(self._tr('context_empty'))
        self._log_lines = [str(item) for item in (payload.get('log_lines') or []) if str(item).strip()]
        self._log_groups = list(payload.get('log_groups') or [])
        self._task_number = int(payload.get('task_number') or 0)
        self._activity_entries = [tuple(item) for item in payload.get('activity_entries', ())] or [
            (entry, any(marker in entry[:32] for marker in ('QUERY_PLAN ', 'QUERY_FINGERPRINT ', 'QUERY_STAGE ', 'QUERY_WARNING ')))
            for entry in self._log_lines
        ]
        if len(self._log_groups) != len(self._activity_entries):
            self._log_groups = [(0, '', False)] * len(self._activity_entries)
        self._refresh_activity_display()
        self.set_external_block_state(
            blocked=bool(payload.get('external_blocked')),
            title=str(payload.get('external_block_title') or ''),
            detail=str(payload.get('external_block_detail') or ''),
        )
        detail_tab_index = int(payload.get('detail_tab_index', 0) or 0)
        if 0 <= detail_tab_index < self.detail_tabs.count():
            self.detail_tabs.setCurrentIndex(detail_tab_index)
        self._refresh_query_limit_hint()
        self._refresh_context_selection_summary()
        self._refresh_page_sort_button()
        self._apply_search_controls_collapsed()
        self._refresh_query_scope_label()

    def _selected_markdown_vaults_from_config(self, config) -> tuple[str, ...]:
        vault_path = normalize_vault_path(getattr(config, 'vault_path', ''))
        ordered: list[str] = []
        seen: set[str] = set()
        raw_values = list(getattr(config, 'md_selected_vault_paths', ()) or ()) or ([vault_path] if vault_path else [])
        for raw_value in raw_values:
            normalized = normalize_vault_path(raw_value)
            lowered = normalized.lower()
            if not normalized or lowered in seen:
                continue
            seen.add(lowered)
            ordered.append(normalized)
        return tuple(ordered)

    def _refresh_query_scope_label(self, config=None) -> None:
        config_value = config or self._config
        selected_vaults = self._selected_markdown_vaults_from_config(config_value)
        current_vault = normalize_vault_path(getattr(config_value, 'vault_path', ''))
        if len(selected_vaults) <= 1:
            self.query_scope_label.clear()
            self.query_scope_label.setVisible(False)
            return
        self.query_scope_label.setText(
            self._tr(
                'query_scope_summary',
                current=(Path(current_vault).name or current_vault or self._tr('none_value')),
                count=len(selected_vaults),
            )
        )
        self.query_scope_label.setVisible(True)

    def search_controls_collapsed(self) -> bool:
        return bool(self._search_controls_collapsed)

    def _toggle_search_controls_collapsed(self) -> None:
        self._search_controls_collapsed = not self._search_controls_collapsed
        self._apply_search_controls_collapsed()

    def _collapsed_search_card_height(self) -> int:
        margins = self.search_card.layout().contentsMargins()
        vertical_padding = margins.top() + margins.bottom()
        row_height = max(self.query_row_host.sizeHint().height(), self.query_edit.sizeHint().height(), self.search_controls_toggle_button.sizeHint().height())
        return row_height + vertical_padding + 8

    def _apply_query_splitter_compaction(self, *, collapsed: bool) -> None:
        if not self.isVisible():
            return
        target_height = (
            self._collapsed_search_card_height()
            if collapsed
            else max(self.query_splitter.height(), self.default_query_splitter_sizes()[0])
        )
        self.query_splitter.setSizes([target_height])

    def _apply_search_controls_collapsed(self) -> None:
        collapsed = bool(self._search_controls_collapsed)
        for widget in (
            self.search_header_widget,
            self.query_hint_label,
            self.search_details_widget,
        ):
            widget.setVisible(not collapsed)
        self.query_status_banner.setVisible(False)
        self.search_controls_toggle_button.setText(self._tr('search_controls_expand') if collapsed else self._tr('search_controls_collapse'))
        if collapsed:
            collapsed_margin = scaled(self._theme, 10, minimum=8)
            self.search_card.layout().setContentsMargins(collapsed_margin, collapsed_margin, collapsed_margin, collapsed_margin)
            self.search_card.layout().setSpacing(4)
            self.search_card.setMinimumHeight(self._collapsed_search_card_height())
            self.search_card.setMaximumHeight(self._collapsed_search_card_height())
        else:
            if self._search_card_default_margins is not None:
                self.search_card.layout().setContentsMargins(*self._search_card_default_margins)
            self.search_card.layout().setSpacing(self._search_card_default_spacing)
            self.search_card.setMinimumHeight(0)
            self.search_card.setMaximumHeight(16777215)
        self.search_card.updateGeometry()
        QtCore.QTimer.singleShot(0, lambda collapsed=collapsed: self._apply_query_splitter_compaction(collapsed=collapsed))
        self.statusMessageChanged.emit(self.query_status_title.text() or self._tr('status_ready'))
        self.resultSummaryChanged.emit(self._tr('query_hits', count=self.results_model.total_count()) if self.results_model.total_count() else self._tr('result_empty'))

    def set_external_block_state(self, *, blocked: bool, title: str = '', detail: str = '') -> None:
        self._external_blocked = blocked
        self._external_block_title = title
        self._external_block_detail = detail
        if blocked:
            shutdown_resident_query_worker(graceful=True)
        query_enabled = not self._busy and not self._external_blocked
        self.search_button.setEnabled(query_enabled)
        self.search_copy_button.setEnabled(query_enabled)
        self._refresh_query_status_banner()

    def rerun_current_query(self) -> None:
        if self._busy or self._external_blocked or not self.query_edit.text().strip():
            return
        self.search()

    def show_log_tab(self) -> None:
        self.activityLogRequested.emit()

    def append_external_log(self, message: str) -> None:
        self._append_log(message, persist=False, category='activity_background')

    def search(self) -> None:
        self._start_query(copy_result=False)

    def _query_menu(self, point):
        menu = self.query_edit.createStandardContextMenu()
        menu.addSeparator()
        action = menu.addAction(self.search_copy_button.text() + '\tCtrl+Enter')
        action.setEnabled(self.search_copy_button.isEnabled())
        action.triggered.connect(self.search_and_copy)
        menu.exec(self.query_edit.mapToGlobal(point))
        menu.deleteLater()

    def search_and_copy(self) -> None:
        self._start_query(copy_result=True)

    def shutdown(self) -> None:
        self._shutting_down = True
        self._clock.stop()
        self._copy_on_success = False
        worker = self._worker
        cancel = getattr(worker, 'cancel', None)
        if callable(cancel):
            cancel()
        shutdown_resident_query_worker(graceful=True)

    def copy_current_context(self) -> None:
        self._rebuild_context_view()
        if not self.results_model.selected_count() or not self._current_context.strip():
            QtWidgets.QMessageBox.information(self, self._tr('copy_empty_title'), self._tr('copy_empty_body'))
            return
        try:
            copy_text(self._current_context)
        except (OSError, subprocess.SubprocessError) as exc:
            message = self._tr('query_copy_failed', error=str(exc))
            self.statusMessageChanged.emit(message)
            self._append_log(message)
            return
        self.statusMessageChanged.emit(self._tr('status_context_copied'))
        self._append_log(self._tr('log_context_copied'))

    def toggle_all_context_rows(self) -> None:
        self.results_model.toggle_all_selection()

    def toggle_page_sort(self) -> None:
        chunk_id = self._selected_chunk_id()
        self.results_model.toggle_page_sort()
        self._restore_selection_by_chunk_id(chunk_id)
        self._refresh_page_sort_button()

    def _sort_by_column(self, column: int) -> None:
        chunk_id = self._selected_chunk_id()
        self.results_model.sort_by_column(column)
        self._restore_selection_by_chunk_id(chunk_id)
        self._refresh_page_sort_button()

    def _handle_table_clicked(self, index: QtCore.QModelIndex) -> None:
        if not index.isValid():
            return
        if index.column() == QueryResultsTableModel.COLUMN_INCLUDE:
            current = self.results_model.data(index, QtCore.Qt.ItemDataRole.CheckStateRole)
            next_state = QtCore.Qt.CheckState.Unchecked if current == QtCore.Qt.CheckState.Checked else QtCore.Qt.CheckState.Checked
            self.results_model.setData(index, next_state, QtCore.Qt.ItemDataRole.CheckStateRole)
            return
        if self._is_context_tab_active():
            self._sync_context_to_row(index.row())

    def _on_table_selection_changed(self, *_args) -> None:
        row = self._selected_row()
        if row is None:
            return
        self._show_preview_for_row(row)
        if self._is_context_tab_active() and not self._programmatic_table_sync:
            self._sync_context_to_row(row)

    def _is_context_tab_active(self) -> bool:
        return self.detail_tabs.currentWidget() is self.context_panel

    def _rebuild_context_hit_targets(self) -> None:
        targets: dict[str, dict[str, int]] = {}
        for section_index, section in enumerate(self._context_sections):
            frag_lines = list(section.get('fragment_lines') or [])
            frag_end_lines = list(section.get('fragment_end_lines') or [])
            frag_hit_keys = list(section.get('fragment_hit_keys') or [])
            for frag_index, hit_keys in enumerate(frag_hit_keys):
                if frag_index >= len(frag_lines):
                    break
                line_no = int(frag_lines[frag_index] or 1)
                end_line_no = int(frag_end_lines[frag_index]) if frag_index < len(frag_end_lines) else line_no
                target_entry = {
                    'section_index': section_index,
                    'fragment_index': frag_index,
                    'line': line_no,
                    'end_line': max(end_line_no, line_no),
                }
                for key in hit_keys:
                    if key and key not in targets:
                        targets[key] = target_entry
        self._context_hit_targets = targets

    def _sync_context_to_row(self, row: int, *, notify_excluded: bool = True) -> bool:
        if not self._is_context_tab_active() or self._programmatic_table_sync:
            return False
        hit = self.results_model.hit_at(row)
        if hit is None:
            return False
        target = self._context_hit_targets.get(result_key(hit))
        if target is None:
            self.context_panel.clear_target_highlight()
            if notify_excluded and self._context_sections:
                title = str(getattr(hit, 'title', '') or '').strip() or self._tr('none_value')
                self.statusMessageChanged.emit(self._tr('context_jump_not_included', title=title))
            return False
        self.context_panel.scroll_to_line(target['line'])
        self.context_panel.highlight_line_range(target['line'], target['end_line'])
        section_index = target['section_index']
        if 0 <= section_index < self.context_jump_combo.count():
            self.context_jump_combo.blockSignals(True)
            self.context_jump_combo.setCurrentIndex(section_index)
            self.context_jump_combo.blockSignals(False)
        self.outline.sync()
        return True

    def _on_context_selection_changed(self) -> None:
        self._refresh_context_selection_summary()
        self._rebuild_context_view()

    def _on_results_ordering_changed(self) -> None:
        header = self.table_view.horizontalHeader()
        if self.results_model.page_sort_active or self.results_model.sort_column is None:
            header.setSortIndicatorShown(False)
        else:
            header.setSortIndicatorShown(True)
            order = QtCore.Qt.SortOrder.DescendingOrder if self.results_model.sort_reverse else QtCore.Qt.SortOrder.AscendingOrder
            header.setSortIndicator(self.results_model.sort_column, order)
        self._refresh_page_sort_button()

    def _selected_row(self) -> int | None:
        model_index = self.table_view.currentIndex()
        if not model_index.isValid():
            return None
        return model_index.row()

    def _selected_chunk_id(self) -> str | None:
        row = self._selected_row()
        hit = self.results_model.hit_at(row) if row is not None else None
        return result_key(hit) if hit is not None else None

    def _restore_selection_by_chunk_id(self, chunk_id: str | None) -> None:
        row = self.results_model.row_for_chunk_id(chunk_id)
        if row is None:
            row = 0 if self.results_model.rowCount() > 0 else None
        if row is None:
            self.preview_panel.set_text(self._tr('preview_empty'))
            return
        model_index = self.results_model.index(row, QueryResultsTableModel.COLUMN_TITLE)
        previous_guard = self._programmatic_table_sync
        self._programmatic_table_sync = True
        try:
            self.table_view.setCurrentIndex(model_index)
            self.table_view.selectRow(row)
            self._show_preview_for_row(row)
        finally:
            self._programmatic_table_sync = previous_guard

    def _show_preview_for_row(self, row: int) -> None:
        hit = self.results_model.hit_at(row)
        if hit is None:
            self.preview_panel.set_text(self._tr('preview_empty'))
            return
        none_value = self._tr('none_value')
        preview_text = (
            f"[{row + 1} / {self.results_model.rowCount()}]  {self._tr('col_page')}：{getattr(hit, 'title', none_value)}\n"
            f"{self._tr('col_anchor')}：{getattr(hit, 'anchor', none_value)}\n"
            f"{self._tr('col_source')}：{getattr(hit, 'source_path', none_value)}\n"
            f"{self._tr('col_score')}：{float(getattr(hit, 'score', 0.0) or 0.0):.1f}/100\n"
            f"{self._tr('col_reason')}：{getattr(hit, 'reason', '') or self._tr('reason_fallback')}\n\n"
            f"{self._tr('preview_excerpt_label')}\n{getattr(hit, 'preview_text', '') or none_value}\n\n"
            f"{self._tr('preview_full_label')}\n{getattr(hit, 'display_text', '') or getattr(hit, 'rendered_text', '') or none_value}"
        )
        self.preview_panel.set_text(preview_text)

    def _selected_hits(self) -> list[object]:
        return self.results_model.selected_hits()

    def _rebuild_context_view(self) -> None:
        if not self._current_query_text and not self.results_model.total_count():
            self._current_context = ''
            self.last_question.hide()
            self._context_sections.clear()
            self.context_panel.set_text(self._tr('context_empty'))
            self._refresh_context_jump_controls()
            return
        old_line = self.context_panel.text_edit.firstVisibleBlock().blockNumber() + 1
        anchor = next((s for s in reversed(self._context_sections) if s['line'] <= old_line), None)
        self.last_question.setVisible(bool(self._current_query_text))
        self.last_question.setToolTip(html.escape(self._current_query_text))
        self.last_question.setText(('Results for · ' if self._en else '结果对应 · ') + self._current_query_text)
        previous = self._current_context
        self._current_context = OmniClipService.compose_context_pack_text(
            self._current_query_text,
            self._selected_hits(),
            export_mode=getattr(self._config, 'context_export_mode', 'standard'),
            language=self._language_code,
            sections=self._context_sections,
        )
        self.copy_context_button.setEnabled(bool(self.results_model.selected_count()) and not self._busy)
        if previous != self._current_context:
            self.context_panel.set_text(self._current_context if self.results_model.selected_count() else self._tr('context_empty'))
        self._refresh_context_jump_controls()
        if anchor and previous != self._current_context:
            for section in self._context_sections:
                if all(section[k] == anchor[k] for k in ('vault', 'source_path', 'title')):
                    self.context_panel.scroll_to_line(section['line'] + old_line - anchor['line'])
                    break

    def _refresh_context_jump_controls(self) -> None:
        label_context_sections(self._context_sections, translate=self._tr)
        self._rebuild_context_hit_targets()
        self.outline.rebuild(self._context_sections)
        total_notes = len(self._context_sections)
        total_fragments = sum(int(section.get('fragments') or 0) for section in self._context_sections)
        self.context_jump_summary_label.setText(
            self._tr('context_jump_summary', notes=total_notes, fragments=total_fragments)
            if total_notes
            else self._tr('context_jump_summary_empty')
        )
        chars = len(self._current_context)
        sources = len({(h.source_vault_path, h.source_family) for h in self._selected_hits()})
        estimate = sum(1 if ord(c) > 127 else .25 for c in self._current_context)
        stats = f'{chars:,} chars · {sources} sources' if self._en else f'{chars:,} 字符 · {sources} 个来源'
        self.context_jump_summary_label.setToolTip(f'{stats} · ≈ {round(estimate):,} tokens')
        current_text = self.context_jump_combo.currentText().strip()
        values = [str(section.get('display') or '') for section in self._context_sections]
        self.context_jump_combo.blockSignals(True)
        self.context_jump_combo.clear()
        self.context_jump_combo.addItems(values)
        if current_text in values:
            self.context_jump_combo.setCurrentIndex(values.index(current_text))
        elif values:
            self.context_jump_combo.setCurrentIndex(0)
        self.context_jump_combo.blockSignals(False)

    def _toggle_reader_focus(self, enabled: bool) -> None:
        if enabled:
            self._reader_layout = self.results_splitter_state()
        self._compact_results()
        self.results_splitter.widget(0).setVisible(not enabled)
        if not enabled and self._reader_layout:
            self.results_splitter.restoreState(QtCore.QByteArray(self._reader_layout))
            self._reader_layout = None
        self.focus_reader.setText(self._tr('exit_reader' if enabled else 'focus_reader'))
        self.exit_focus.setEnabled(enabled)
        self.detail_tabs.currentWidget().text_edit.setFocus()

    def _step_preview(self, direction: int) -> None:
        row = self._selected_row()
        row = (row + direction) if row is not None else 0
        while 0 <= row < self.results_model.rowCount() and self.table_view.isRowHidden(row):
            row += direction
        if 0 <= row < self.results_model.rowCount():
            self.table_view.selectRow(row)
            self.table_view.scrollTo(self.results_model.index(row, 0))

    def _step_context(self, direction: int) -> None:
        editor = self.context_panel.text_edit
        current_line = editor.firstVisibleBlock().blockNumber() + 1
        markers = [line for section in self._context_sections for line in section['fragment_lines']]
        if direction > 0:
            target = next((line for line in markers if line > current_line), None)
        else:
            target = next((line for line in reversed(markers) if line < current_line), None)
        if target is not None:
            self.context_panel.scroll_to_line(target)

    def _jump_to_context_index(self, index: int) -> None:
        if 0 <= index < len(self._context_sections):
            self.context_panel.scroll_to_line(int(self._context_sections[index].get('line') or 1))

    def _show_result_menu(self, point) -> None:
        index = self.table_view.indexAt(point)
        if not index.isValid():
            return
        hit = self.results_model.hit_at(index.row())
        if hit is None:
            return
        self.table_view.selectRow(index.row())
        menu = QtWidgets.QMenu(self.table_view)
        self._add_source_actions(menu, hit)
        menu.exec(self.table_view.viewport().mapToGlobal(point))

    def _add_selected_source_actions(self, menu) -> None:
        row = self._selected_row()
        hit = self.results_model.hit_at(row) if row is not None else None
        if hit is not None:
            self._add_source_actions(menu, hit)

    def _add_source_actions(self, menu, hit) -> None:
        source = Path(hit.source_path) if hit.source_path else None
        if source is not None and not source.is_absolute():
            root = getattr(hit, 'source_vault_path', '') or getattr(self._config, 'vault_path', '')
            source = Path(root) / source if root else None
        menu.addSeparator()
        if source is not None and source.is_file():
            menu.addAction(self._tr('result_open_source'), lambda: self._open_result_path(source))
        if source is not None and source.parent.is_dir():
            menu.addAction(self._tr('result_open_location'), lambda: self._open_result_path(source.parent))
        if source is not None:
            menu.addAction(self._tr('result_copy_path'), lambda: copy_text(str(source)))
        menu.addAction(self._tr('result_copy_excerpt'), lambda: copy_text(
            hit.display_text or hit.rendered_text or hit.preview_text
        ))

    def _open_result_path(self, path: Path) -> None:
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
            QtWidgets.QMessageBox.warning(self, self._tr('result_open_source'), self._tr('result_open_failed', path=path))

    def _jump_to_context_section(self, display_text: str) -> None:
        selected = str(display_text or '').strip()
        if not selected:
            return
        for section in self._context_sections:
            if str(section.get('display')) != selected:
                continue
            self.context_panel.scroll_to_line(int(section.get('line') or 1))
            return

    def _refresh_context_selection_summary(self) -> None:
        total = self.results_model.total_count()
        selected = self.results_model.selected_count()
        if total <= 0:
            self.context_selection_label.setText(self._tr('context_selection_empty'))
            self.context_toggle_button.setText(self._tr('context_select_all'))
            self.context_toggle_button.setEnabled(False)
        else:
            self.context_selection_label.setText(self._tr('context_selection_summary', selected=selected, total=total))
            self.context_toggle_button.setText(self._tr('context_clear_all') if self.results_model.are_all_selected() else self._tr('context_select_all'))
            self.context_toggle_button.setEnabled(True)
        self._refresh_query_status_banner()

    def _refresh_page_sort_button(self) -> None:
        self.page_sort_button.setText(self._tr('page_sort_restore_button') if self.results_model.page_sort_active else self._tr('page_sort_button'))
        self.page_sort_button.setEnabled(self.results_model.total_count() > 0)

    def _deserialize_page_blocklist_rules(self) -> list[tuple[bool, str]]:
        parsed: list[tuple[bool, str]] = []
        for raw_line in str(getattr(self._config, 'page_blocklist_rules', '') or '').splitlines():
            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue
            enabled = True
            pattern = line
            if '\t' in line:
                flag, rest = line.split('\t', 1)
                if flag in {'0', '1'}:
                    enabled = flag == '1'
                    pattern = rest.strip()
            if pattern:
                parsed.append((enabled, pattern))
        return parsed

    def _refresh_page_blocklist_summary(self) -> None:
        enabled, total = count_enabled_page_filter_rules(getattr(self._config, 'page_blocklist_rules', '') or '')
        en = self._language_code.startswith('en')
        kinds = [label for attr, label in (('rag_filter_core_enabled', 'Basic' if en else '基础'),
                                          ('rag_filter_extended_enabled', 'Extended' if en else '扩展'),
                                          ('rag_filter_custom_rules', 'Custom' if en else '自定义'))
                 if str(getattr(self._config, attr, '') or '').strip()]
        privacy = (' · Context filters · ' if en else ' · 上下文隐私保护 · ') + (' / '.join(kinds) or ('Off' if en else '关闭'))
        self.page_blocklist_summary_label.setText(self._tr('page_blocklist_summary', enabled=enabled, total=total) + privacy)

    def _refresh_query_limit_hint(self) -> None:
        self.query_limit_hint_label.setText(
            render_query_limit_hint(
                self._query_limit_recommendation,
                current_limit=self.limit_edit.text().strip(),
                translate=self._tr,
            )
        )

    def _set_query_status(self, *, mode: str, title: str, detail: str) -> None:
        for widget in (self.query_status_banner, self.query_status_title, self.query_status_detail):
            widget.setProperty('mode', mode)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()
        self.query_status_title.setText(title)
        self.query_status_detail.setText(detail)
        self.query_status_button.setProperty('mode', mode)
        self.query_status_button.style().unpolish(self.query_status_button)
        self.query_status_button.style().polish(self.query_status_button)
        self.query_status_button.setToolTip(f'{title}\n{detail}'.strip())
        if mode == 'running':
            percent = float((self._query_progress_payload or {}).get('overall_percent') or 0.0)
            stage = query_progress_stage_label(
                self._query_progress_payload,
                translate=self._tr,
                compact=True,
            )
            elapsed = int(time.monotonic() - (self._query_started_monotonic or time.monotonic()))
            if self._cancelling:
                stage = 'Cancelling' if self._en else '正在取消'
            progress = self._query_progress_payload or {}
            if not self._cancelling and progress.get('resource_state'):
                self.query_status_banner.setVisible(True)
                if progress['resource_state'] == 'waiting':
                    stage = 'Waiting for memory' if self._en else '等待资源'
                elif progress['resource_state'] == 'limited':
                    stage = 'Low memory' if self._en else '低资源运行'
            prefix = f"{progress['vault_index']}/{progress['vault_total']} · " if progress.get('vault_total', 0) > 1 else ''
            chip_text = f'{prefix}{stage}'
            if not self._cancelling and percent > 0:
                chip_text += f' · {percent:.0f}%'
            if self._query_started_monotonic is not None:
                chip_text += f' · {elapsed}s'
        elif mode == 'blocked':
            chip_text = self._tr('query_status_chip_blocked')
        elif mode == 'error':
            chip_text = self._tr('query_status_chip_failed')
        elif mode == 'done':
            chip_text = self._tr('query_status_view_results', count=self._query_last_result_count)
            self.query_status_button.setToolTip(html.escape(self._current_query_text) + '\n' + self.query_status_button.toolTip())
        else:
            chip_text = self._tr('query_status_chip_idle')
        self.query_status_button.setEnabled(mode == 'done')
        self.query_status_button.setText(chip_text)
        self.query_status_button.update()
        self._update_query_progress_panel(mode=mode, detail=detail)

    def _friendly_running_stage_title(self, payload: dict[str, object]) -> str:
        if self._cancelling:
            return 'Cancelling query...' if self._en else '正在取消查询…'
        res_state = str(payload.get('resource_state') or '').strip().lower()
        if res_state == 'waiting':
            return 'Waiting for available memory...' if self._en else '正在等待可用资源…'
        stage_status = str(payload.get('stage_status') or '').strip().lower()
        stage_map = (
            {
                'prepare': 'Preparing query...',
                'lexical': 'Searching keywords...',
                'vector': 'Running semantic retrieval...',
                'rerank': 'Reranking candidate passages...',
                'finalize': 'Organizing results...',
                'context': 'Preparing context pack...',
                'query_vault': 'Searching knowledge base...',
            }
            if self._en
            else {
                'prepare': '正在准备查询',
                'lexical': '正在检索关键词',
                'vector': '正在进行语义检索',
                'rerank': '正在对候选内容进行重排',
                'finalize': '正在整理查询结果',
                'context': '正在组装上下文',
                'query_vault': '正在检索知识库',
            }
        )
        if stage_status in stage_map:
            return stage_map[stage_status]
        fallback = query_progress_stage_label(payload, translate=self._tr, compact=False)
        return fallback or ('Searching...' if self._en else '正在查询…')

    def _update_query_progress_panel(self, *, mode: str, detail: str) -> None:
        if mode != 'running':
            self.query_progress_panel.hide()
            return
        payload = self._query_progress_payload or {}
        percent = float(payload.get('overall_percent') or 0.0)
        res_state = str(payload.get('resource_state') or '').strip().lower()
        self.query_progress_title.setText(self._friendly_running_stage_title(payload))
        if self._query_started_monotonic is not None:
            elapsed = max(time.monotonic() - self._query_started_monotonic, 0.0)
            self.query_progress_elapsed.setText(
                f'Elapsed {elapsed:.1f}s' if self._en else f'已用时 {elapsed:.1f} 秒'
            )
            self.query_progress_elapsed.show()
        else:
            self.query_progress_elapsed.hide()
        if self._cancelling or res_state == 'waiting' or percent <= 0.0:
            self.query_progress_bar.setRange(0, 0)
        else:
            self.query_progress_bar.setRange(0, 100)
            self.query_progress_bar.setValue(min(max(int(round(percent)), 1), 100))
        detail_parts: list[str] = []
        vault_total = int(payload.get('vault_total') or 0)
        vault_index = int(payload.get('vault_index') or 0)
        if vault_total > 1 and vault_index > 0:
            detail_parts.append(
                f'Vault {vault_index}/{vault_total}' if self._en else f'知识库 {vault_index}/{vault_total}'
            )
        clean_detail = str(detail or '').strip()
        if clean_detail:
            detail_parts.append(clean_detail)
        if self.results_model.rowCount() > 0:
            detail_parts.append(
                'Showing previous results until ready' if self._en else '新结果返回前暂保留上次结果'
            )
        self.query_progress_detail.setText('  ·  '.join(detail_parts))
        self.query_progress_panel.show()

    def _refresh_query_status_banner(self) -> None:
        self.query_status_banner.setVisible(False)
        if self._busy:
            payload = self._query_progress_payload or {}
            percent = float(payload.get('overall_percent') or 0.0)
            self._set_query_status(
                mode='running',
                title=self._tr('query_status_running_title', percent=percent),
                detail=(notice_text(payload, self._language_code.startswith('en')) if payload.get('resource_state')
                        else query_progress_detail(payload, translate=self._tr)),
            )
            return
        if self._external_blocked:
            self._set_query_status(
                mode='blocked',
                title=self._external_block_title or self._tr('query_status_blocked_title'),
                detail=self._external_block_detail or self._tr('query_status_blocked_detail'),
            )
            return
        if self._query_last_error:
            self._set_query_status(
                mode='error',
                title=self._tr('query_status_failed_title'),
                detail=self._tr('query_status_failed_detail', error=self._query_last_error),
            )
            return
        if self._query_last_completed_at > 0:
            title_key = 'query_status_done_title_copied' if self._query_last_copied else 'query_status_done_title'
            completed_at = time.strftime('%H:%M', time.localtime(self._query_last_completed_at))
            self._set_query_status(
                mode='done',
                title=self._tr(title_key, time=completed_at),
                detail=self._tr('query_status_done_detail', count=self._query_last_result_count),
            )
            return
        self._set_query_status(
            mode='idle',
            title=self._tr('query_status_idle_title'),
            detail=self._tr('query_status_idle_detail'),
        )

    def _refresh_query_runtime_hint(self) -> None:
        warnings = self._query_source_messages()
        requirement_messages = self._query_runtime_requirement_messages()
        if not warnings and not requirement_messages:
            self.query_runtime_hint_label.clear()
            self.query_runtime_hint_label.setVisible(False)
            return
        lines = []
        for item, warning_text in warnings:
            message = html.escape(warning_text).replace('\n', '<br/>')
            if item == 'markdown_vector_runtime_unavailable':
                message = f"{message} <a href=\"runtime-repair\">{html.escape(self._tr('query_runtime_repair_link'))}</a>"
            lines.append(message)
        if requirement_messages:
            if self._runtime_details_open:
                lines.extend(html.escape(message).replace('\n', '<br/>') for message in requirement_messages)
            label = self._tr('search_controls_collapse' if self._runtime_details_open else 'activity_view_details')
            lines.append(f'<a href="query-details">{html.escape(label)}</a>')
        self.query_runtime_hint_label.setText('<br/>'.join(lines))
        self.query_runtime_hint_label.setVisible(not self._search_controls_collapsed)

    @staticmethod
    def _format_gib(value: object) -> str:
        try:
            return f'{int(value or 0) / 1024**3:.2f}'
        except (TypeError, ValueError):
            return '0.00'

    def _query_runtime_requirement_messages(self) -> tuple[str, ...]:
        messages: list[str] = []
        for requirement in self._query_runtime_requirements:
            if not isinstance(requirement, dict):
                continue
            vault_path = str(requirement.get('vault_path') or '').strip()
            vault_name = Path(vault_path).name if vault_path else ''
            scope = self._tr('query_runtime_requirement_scope', vault=vault_name) if vault_name else ''
            kind = str(requirement.get('kind') or '')
            reason = str(requirement.get('reason') or '')
            if kind == 'cuda_memory':
                current = dict(requirement.get('current') or {})
                required = dict(requirement.get('required') or {})
                if current:
                    messages.append(self._tr(
                        'query_runtime_requirement_cuda_memory_current',
                        scope=scope,
                        commit_headroom=self._format_gib(current.get('commit_headroom_bytes')),
                        commit_usage=float(current.get('commit_usage_percent') or 0.0),
                        physical_available=self._format_gib(current.get('available_physical_bytes')),
                    ))
                error_class = str(requirement.get('error_class') or '').strip()
                error_message = str(requirement.get('error_message') or '').strip()
                if reason == 'cuda_memory_to_cpu' and (error_class or error_message):
                    detail = ': '.join(part for part in (error_class, error_message) if part)
                    messages.append(self._tr(
                        'query_runtime_requirement_cuda_allocation_failed',
                        scope=scope,
                        error=detail,
                    ))
                messages.append(self._tr(
                    'query_runtime_requirement_cuda_needed',
                    min_commit_headroom=self._format_gib(required.get('min_commit_headroom_bytes')),
                    max_commit_usage=float(required.get('max_commit_usage_percent') or 0.0),
                    min_physical_available=self._format_gib(required.get('min_physical_available_bytes')),
                ))
            elif kind == 'reranker':
                error_class = str(requirement.get('error_class') or '').strip()
                error_message = str(requirement.get('error_message') or '').strip()
                detail = ': '.join(part for part in (error_class, error_message) if part) or self._tr('none_value')
                if reason == 'reranker_runtime_incompatible':
                    messages.append(self._tr(
                        'query_runtime_requirement_reranker_runtime_incompatible',
                        scope=scope,
                    ))
                    continue
                if reason == 'reranker_query_circuit_open':
                    messages.append(self._tr(
                        'query_runtime_requirement_reranker_circuit',
                        scope=scope,
                        error=detail,
                    ))
                elif reason in {
                    'reranker_system_memory_guard',
                    'reranker_resource_guard',
                }:
                    current = dict(requirement.get('current') or {})
                    required = dict(requirement.get('required') or {})
                    messages.append(self._tr(
                        'query_runtime_requirement_reranker_memory_guard',
                        scope=scope,
                        commit_headroom=self._format_gib(current.get('commit_headroom_bytes')),
                        physical_available=self._format_gib(current.get('available_physical_bytes')),
                        cuda_free=self._format_gib(current.get('cuda_free_bytes')),
                        required_commit=self._format_gib(required.get('min_commit_headroom_bytes')),
                        required_physical=self._format_gib(required.get('min_physical_available_bytes')),
                        required_cuda=self._format_gib(required.get('min_cuda_free_bytes')),
                    ))
                    messages.append(self._tr('query_runtime_requirement_reranker_memory_guard_action'))
                    continue
                elif reason == 'model_missing':
                    messages.append(self._tr(
                        'query_runtime_requirement_reranker_model_missing',
                        scope=scope,
                        model=str(requirement.get('model') or ''),
                    ))
                else:
                    messages.append(self._tr(
                        'query_runtime_requirement_reranker_failed',
                        scope=scope,
                        error=detail,
                    ))
                messages.append(self._tr('query_runtime_requirement_reranker_needed'))
        return tuple(dict.fromkeys(message for message in messages if message.strip()))

    def _handle_runtime_hint_link(self, href: str) -> None:
        if href == 'query-details':
            self._runtime_details_open = not self._runtime_details_open
            self._refresh_query_runtime_hint()
        elif str(href).strip().lower() == 'runtime-repair':
            self.runtimeRepairRequested.emit()

    def _backend_enabled(self, config) -> bool:
        return (config.vector_backend or 'disabled').strip().lower() not in {'', 'disabled', 'none', 'off'}

    def _selected_query_families(self) -> tuple[str, ...]:
        families: list[str] = []
        if self.source_markdown_check.isChecked():
            families.append('markdown')
        if self.source_pdf_check.isChecked():
            families.append('pdf')
        if self.source_tika_check.isChecked():
            families.append('tika')
        return tuple(families)

    def _validate_query_request(self, *, copy_result: bool):
        if self._busy:
            QtWidgets.QMessageBox.information(self, self._tr('busy_title'), self._tr('busy_body'))
            return None
        if self._external_blocked:
            QtWidgets.QMessageBox.information(self, self._tr('cannot_start_title'), self._external_block_detail or self._tr('stop_watch_first_body'))
            return None
        query_text = self.query_edit.text().strip()
        if not query_text:
            QtWidgets.QMessageBox.information(self, self._tr('empty_query_title'), self._tr('empty_query_body'))
            return None
        allowed_families = self._selected_query_families()
        if not allowed_families:
            QtWidgets.QMessageBox.information(self, self._tr('query_source_none_title'), self._tr('query_source_none_body'))
            return None
        try:
            score_threshold = float(self.threshold_edit.text().strip() or '0')
            limit = int(self.limit_edit.text().strip() or '15')
        except ValueError:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), self._tr('number_invalid'))
            return None
        if limit <= 0 or score_threshold < 0:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), self._tr('number_invalid'))
            return None
        config = self._config
        paths = self._paths
        if self._runtime_snapshot_provider is not None:
            try:
                provided_config, provided_paths = self._runtime_snapshot_provider()
                if provided_config is not None and provided_paths is not None:
                    config = provided_config
                    paths = provided_paths
                    self._config = config
                    self._paths = paths
            except Exception:
                LOGGER.exception('Failed to collect the latest runtime snapshot for query validation; falling back to cached config.')
        vault_path = normalize_vault_path(getattr(config, 'vault_path', ''))
        if not vault_path:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), self._tr('choose_vault_first'))
            return None
        selected_vaults = self._selected_markdown_vaults_from_config(config)
        if 'markdown' in allowed_families and not selected_vaults:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), self._tr('choose_vault_first'))
            return None
        config = replace(
            config,
            vault_path=vault_path,
            query_limit=limit,
            query_score_threshold=score_threshold,
            md_selected_vault_paths=list(selected_vaults),
        )
        paths = ensure_data_paths(getattr(config, 'data_root', None), vault_path)
        if 'markdown' in allowed_families and self._backend_enabled(config) and not is_local_model_ready(config, paths):
            model_dir = get_local_model_dir(config, paths)
            QtWidgets.QMessageBox.warning(
                self,
                self._tr('cannot_start_title'),
                f"{self._tr('model_missing')}\n\n{model_dir}\n\n{self._tr('workspace_subtitle')}",
            )
            return None
        return query_text, score_threshold, config, paths, copy_result, allowed_families

    def _start_query(self, *, copy_result: bool) -> None:
        prepared = self._validate_query_request(copy_result=copy_result)
        if prepared is None:
            return
        query_text, score_threshold, config, paths, copy_result, allowed_families = prepared
        selected_vaults = self._selected_markdown_vaults_from_config(config)
        self._history_path = local_history.scope(paths, selected_vaults, config.vault_path)
        self._busy = True
        self._cancelling = False
        self.cancel_query_button.show()
        self.cancel_query_button.setEnabled(True)
        self.history_button.setEnabled(False)
        self._clock.start()
        self._query_started_monotonic = time.monotonic()
        self._copy_on_success = copy_result
        self._query_last_error = ''
        self._query_progress_payload = {'overall_percent': 0.0, 'stage_status': 'prepare'}
        self.search_button.setEnabled(False)
        self.search_copy_button.setEnabled(False)
        self.copy_context_button.setEnabled(False)
        self.page_blocklist_button.setEnabled(False)
        self.sensitive_filter_button.setEnabled(False)
        self.statusMessageChanged.emit(f"{self._tr('search_button')}…")
        self._runtime_details_open = False
        self._task_number += 1
        self._append_log(query_text, category='activity_query_start')
        self._refresh_query_scope_label(config)
        self._refresh_query_status_banner()
        if len(selected_vaults) > 1:
            worker = MultiVaultQueryWorker(
                config=replace(config, md_selected_vault_paths=list(selected_vaults)),
                query_text=query_text,
                copy_result=False,
                score_threshold=score_threshold,
                allowed_families=allowed_families,
            )
        else:
            worker = QueryWorker(
                config=config,
                paths=paths,
                query_text=query_text,
                copy_result=False,
                score_threshold=score_threshold,
                allowed_families=allowed_families,
            )
        worker.progress.connect(self._on_query_progress)
        worker.succeeded.connect(self._on_query_success)
        worker.failed.connect(self._on_query_failure)
        worker.finished.connect(self._on_query_finished)
        self._worker = worker
        worker.start()

    def cancel_query(self):
        if not self._busy or self._cancelling or not self._query_started_monotonic:
            return
        self._cancelling = True
        self._copy_on_success = False
        self.cancel_query_button.setEnabled(False)
        self._worker.request_cancel()
        self._refresh_query_status_banner()

    def _ignore_query_signal(self) -> bool:
        sender = self.sender()
        return self._shutting_down or (sender is not None and sender is not self._worker)

    def _on_query_progress(self, payload: object) -> None:
        if self._ignore_query_signal():
            return
        if isinstance(payload, dict):
            self._query_progress_payload = payload
            self._refresh_query_status_banner()

    def _on_query_success(self, payload: object) -> None:
        if self._ignore_query_signal():
            return
        if self._cancelling or not isinstance(payload, QueryTaskResult):
            return
        result = payload.result
        hits = list(getattr(result, 'hits', []))
        if self._history_path:
            try:
                local_history.record(self._history_path, payload.query_text)
            except (OSError, ValueError):
                self._append_log('History unavailable' if self._en else '历史未写入，请检查历史文件或目录权限')
        self._context_sections.clear()
        self._current_query_text = payload.query_text
        self.views.search.clear()
        self.views.minimum.setValue(0)
        self.views.selected.setCurrentIndex(0)
        self.views.search.setToolTip(html.escape(payload.query_text))
        self._query_last_completed_at = time.time()
        self.query_status_button.setAccessibleDescription(payload.query_text)
        self._query_last_result_count = len(hits)
        self._query_last_copied = False
        self._query_last_error = ''
        insights = getattr(result, 'insights', None)
        self._query_runtime_warnings = tuple(getattr(insights, 'runtime_warnings', ()) or ())
        self._query_scoped_warnings = tuple(getattr(insights, 'scoped_warnings', ()) or ())
        self._query_runtime_requirements = tuple(
            dict(item)
            for item in (getattr(insights, 'runtime_requirements', ()) or ())
            if isinstance(item, dict)
        )
        self._refresh_query_runtime_hint()
        self._query_limit_recommendation = asdict(insights.recommendation) if getattr(insights, 'recommendation', None) is not None else None
        self._refresh_query_limit_hint()
        self.results_model.set_results(hits)
        if hits:
            self._restore_selection_by_chunk_id(result_key(hits[0]))
        else:
            self.preview_panel.set_text(self._tr('no_results'))
        self._rebuild_context_view()
        self.resultSummaryChanged.emit(self._tr('query_hits', count=len(hits)))
        # Commit only the merged, filtered desktop context, never per-vault intermediates.
        copy_requested = self._copy_on_success
        self._copy_on_success = False
        status = self._tr('status_query_done')
        if copy_requested and hits and self._current_context.strip():
            try:
                copy_text(self._current_context)
            except (OSError, subprocess.SubprocessError) as exc:
                status = self._tr('query_copy_failed', error=str(exc))
            else:
                self._query_last_copied = True
                status = self._tr('status_query_copied')
        self.statusMessageChanged.emit(status)
        started = self._query_started_monotonic
        self._query_started_monotonic = None
        completion = self._tr('activity_query_complete', count=len(hits)) if started is None else self._tr(
            'activity_query_complete_timed', count=len(hits), elapsed=time.monotonic() - started,
        )
        self.query_status_button.setToolTip(completion + (' · See Activity Log' if self._language_code.startswith('en') else ' · 设备与来源详见活动日志'))
        sections = [completion, f'  {payload.query_text}']
        if copy_requested and hits:
            sections.append(status)
        source_lines = self._query_source_messages()
        if source_lines:
            sections.append(self._tr('activity_query_sources'))
            sections.extend(f'  • {message}' for _, message in source_lines)
        requirements = self._query_runtime_requirement_messages()
        reranker = getattr(insights, 'reranker', None)
        if reranker is not None and getattr(reranker, 'enabled', False):
            if getattr(reranker, 'applied', False):
                sections.append(self._tr('log_reranker_applied', device=getattr(reranker, 'actual_device', '') or reranker.resolved_device, count=reranker.reranked_count))
            elif not requirements:
                sections.append(self._tr('log_reranker_skipped', reason=reranker.skipped_reason or self._tr('none_value')))
        if requirements and not source_lines:
            sections.append(self._tr('activity_query_attention'))
        self._append_log('\n'.join(sections), category='activity_query_result')
        if requirements:
            self._append_log('\n\n'.join(requirements), category='activity_query_resources', technical=True)
        persist_trace = bool(getattr(self._config, 'query_trace_logging_enabled', False))
        diagnostic_scope = ''
        traces = tuple(getattr(insights, 'trace_lines', ()) or ())
        for index, trace_line in enumerate(traces):
            if trace_line.startswith('QUERY_PLAN '):
                diagnostic_scope = ''
                if index + 1 < len(traces) and traces[index + 1].startswith('QUERY_FINGERPRINT '):
                    fields = self._diagnostic_fields(traces[index + 1].partition(' ')[2])
                    diagnostic_scope = Path(str(fields.get('workspace_realpath') or '')).name
            if trace_line.startswith('QUERY_FINGERPRINT '):
                fields = self._diagnostic_fields(trace_line.partition(' ')[2])
                diagnostic_scope = Path(str(fields.get('workspace_realpath') or '')).name
            self._append_log(trace_line, persist=persist_trace, technical=True, scope=diagnostic_scope)
        for code, _ in source_lines:
            if self._tr(f'query_runtime_warning_{code}') == f'query_runtime_warning_{code}':
                self._append_log(f'QUERY_WARNING {code}')
        self.detail_tabs.setCurrentIndex(1)
        self._refresh_query_status_banner()
        self.resultsRequested.emit()

    def _on_query_failure(self, message: str, traceback_text: str) -> None:
        if self._cancelling:
            return
        if self._ignore_query_signal():
            return
        self._query_runtime_warnings = ()
        self._query_scoped_warnings = ()
        self._query_runtime_requirements = ()
        self._refresh_query_runtime_hint()
        error_body = message.strip() or traceback_text.strip() or self._tr('cannot_start_title')
        self._query_last_error = error_body
        self._query_started_monotonic = None
        self._append_log(error_body, category='activity_query_failure')
        self.statusMessageChanged.emit(f"{self._tr('search_button')}：{error_body}")
        if traceback_text.strip() and traceback_text.strip() != error_body:
            self._append_log(traceback_text.strip(), technical=True)
        QtWidgets.QMessageBox.critical(self, self._tr('search_button'), error_body)
        self.show_log_tab()

    def _on_query_finished(self) -> None:
        if self._ignore_query_signal():
            return
        self._copy_on_success = False
        self._busy = False
        self._clock.stop()
        self._history_path = None
        self.cancel_query_button.hide()
        self.history_button.setEnabled(True)
        if self._cancelling:
            self._query_started_monotonic = None
            message = 'Cancelled · results unchanged' if self._en else '查询已取消 · 保留原结果'
            self.statusMessageChanged.emit(message)
            self._append_log(message, category='activity_query_result')
            self._cancelling = False
        self.search_button.setEnabled(not self._external_blocked)
        self.search_copy_button.setEnabled(not self._external_blocked)
        self.copy_context_button.setEnabled(bool(self.results_model.selected_count()))
        self.page_blocklist_button.setEnabled(True)
        self.sensitive_filter_button.setEnabled(True)
        self._worker = None
        self._refresh_query_status_banner()

    def _query_warning_text(self, code: str) -> str:
        key = f'query_runtime_warning_{code}'
        message = self._tr(key)
        return self._tr('query_runtime_warning_unknown') if message == key else message

    def _query_source_messages(self) -> list[tuple[str, str]]:
        scoped_codes = {code for _, code in self._query_scoped_warnings}
        messages = [
            (code, self._query_warning_text(code))
            for code in self._query_runtime_warnings if code not in scoped_codes
        ]
        for path, code in self._query_scoped_warnings:
            scope = self._tr('query_runtime_requirement_scope', vault=Path(path).name or path)
            messages.append((code, f'{scope}{self._query_warning_text(code)}'))
        return messages

    def _append_log(
        self, message: str, *, persist: bool = True, category: str = '', technical: bool = False, scope: str = '',
    ) -> None:
        text_value = str(message or '').strip()
        if not text_value:
            return
        if text_value.startswith('Traceback (most recent call last):'):
            if not technical:
                self._append_log(text_value.splitlines()[-1], category=category, persist=False)
            technical = True
        if persist:
            LOGGER.info('%s', text_value)
        marker, _, raw = text_value.partition(' ')
        diagnostic_titles = {
            'QUERY_PLAN': 'activity_plan',
            'QUERY_FINGERPRINT': 'activity_environment',
            'QUERY_STAGE': 'activity_stages',
            'QUERY_WARNING': 'activity_diagnostics',
        }
        technical = technical or marker in diagnostic_titles
        if technical:
            self.log_copy_raw.setEnabled(True)
            category = category or diagnostic_titles.get(marker, 'activity_diagnostics')
        display = text_value
        if marker in ('QUERY_PLAN', 'QUERY_FINGERPRINT', 'QUERY_STAGE'):
            fields = self._diagnostic_fields(raw)
            if fields:
                display = self._render_diagnostic(marker, fields)
        if scope:
            display = f'{scope} · {display}'
        stamp = time.strftime('%H:%M:%S')
        prefix = f"{self._tr(category)}\n" if category else ''
        query = category.startswith('activity_query') or (technical and category != 'activity_background' and self._busy)
        group = self._task_number if query else 0
        warning = category == 'activity_query_failure' or marker == 'QUERY_WARNING' or any(
            key in text_value.casefold() for key in ('失败', '错误', '异常', '跳过', '未启用', '降级', 'warning', 'failed', 'error:', 'disabled', 'skipped'))
        heading = f'{stamp}  {prefix}'
        if technical and self._log_groups and self._log_groups[-1][0] == group and self._activity_entries[-1][1]:
            heading = '    ' + prefix
        entry = heading + '\n'.join(
            ('    ' if category or index else '') + line
            for index, line in enumerate(display.splitlines())
        )
        if group:
            entry = f'#{group}  ' + entry
        if category == 'activity_query_result' and self._query_runtime_requirements:
            warning = True
        self._log_groups.append((group, category, warning))
        del self._log_groups[:-1000]
        self._activity_entries.append((entry, technical))
        del self._activity_entries[:-1000]
        self._log_lines.append(f'{stamp}  {text_value}' if technical else entry)
        del self._log_lines[:-1000]
        if not self.follow.isChecked():
            self.copy_event.setEnabled(False)
            return
        if self._activity_visible(len(self._activity_entries) - 1, technical):
            separator = '\n' if self.log_panel.text_edit.document().blockCount() > 1 else ''
            self.log_panel.append_text(separator + entry)

    @staticmethod
    def _diagnostic_fields(raw: str) -> dict:
        try:
            fields = json.loads(raw)
        except ValueError:
            return {}
        return fields if isinstance(fields, dict) else {}

    def _render_diagnostic(self, marker: str, fields: dict) -> str:
        field_order = {
            'QUERY_PLAN': (
                ('query_text', 'query'), ('query_mode', 'mode'), ('allowed_families', 'scope'),
                ('planned_device', 'device'), ('expected_steps', 'steps'),
            ),
            'QUERY_FINGERPRINT': (
                ('exe_version', 'version'), ('resolved_device', 'device'),
                ('cuda_is_available', 'cuda'), ('gpu_execution_state', 'verified'),
            ),
            'QUERY_STAGE': (
                ('vector_actual_device', 'device'), ('reranker_actual_device', 'reranker'),
                ('lexical_candidates_raw', 'lexical'), ('vector_candidates_raw', 'vector'),
                ('fusion_candidates_raw', 'fusion'), ('final_after_filters', 'hits'),
                ('reranker_skip_reason', 'skip'), ('extension_issues', 'issues'), ('stage_ms', 'timing'),
            ),
        }
        lines = [f'[{marker}]']
        for key, label in field_order[marker]:
            value = fields.get(key)
            if value is None or value == '' or value == {}:
                continue
            if key == 'stage_ms' and isinstance(value, dict):
                stages = {'lexical': '字面检索', 'vector': '语义检索', 'fusion': '合并', 'rerank': '重排', 'finalize': '整理'}
                value = ' · '.join(
                    f"{stages.get(name, name) if self._language_code.startswith('zh') else name} {duration}"
                    for name, duration in value.items()
                )
            elif isinstance(value, dict):
                value = ' · '.join(
                    f"{name}={item.get('reason', item) if isinstance(item, dict) else item}"
                    for name, item in value.items()
                )
            elif isinstance(value, list):
                value = ' → '.join(str(item) for item in value)
            lines.append(f"  {self._tr(f'activity_field_{label}')} · {value}")
        if len(lines) == 1:
            lines.extend(f'  {key} · {value}' for key, value in fields.items())
        return '\n'.join(lines)

    def _copy_safe_diagnostics(self):
        rows = []
        for line in self._log_lines:
            stamp, sep, raw = line.partition('  QUERY_STAGE ')
            if not sep or len(stamp) != 8:
                continue
            data = self._diagnostic_fields(raw)
            row = {key: data[key] for key in ('lexical_candidates_raw', 'vector_candidates_raw',
                                              'final_after_filters', 'reranker_applied')
                   if type(data.get(key)) in (int, bool)}
            for key in ('vector_actual_device', 'reranker_actual_device'):
                value = data.get(key)
                if value in ('directml', 'cpu', 'cuda', 'cuda:0'):
                    row[key] = value
            if row:
                rows.append(row)
        en = self._language_code.startswith('en')
        if rows:
            QtWidgets.QApplication.clipboard().setText(json.dumps(rows, indent=2))
            self.statusMessageChanged.emit('Summary copied' if en else '已复制脱敏摘要')
        else:
            self.statusMessageChanged.emit('No diagnostics yet' if en else '尚无查询诊断数据，剪贴板未更改')

    def _copy_raw_diagnostics(self) -> None:
        raw = [
            line for line, (_, technical) in zip(self._log_lines, self._activity_entries)
            if technical
        ]
        if raw:
            en = self._language_code.startswith('en')
            choice = QtWidgets.QMessageBox.StandardButton
            if QtWidgets.QMessageBox.question(self, self._tr('activity_copy_raw'),
                    'Raw logs may contain queries and local paths. Copy anyway?' if en else
                    '原始诊断可能包含查询词、用户名和本地路径。对外分享建议使用「复制脱敏摘要」。仍要复制原始诊断吗？',
                    choice.Yes | choice.No, choice.No) != choice.Yes:
                return
            QtWidgets.QApplication.clipboard().setText('\n\n'.join(raw))
            self.statusMessageChanged.emit(self._tr('activity_raw_copied'))

    def _activity_visible(self, i, technical):
        if technical and not self.log_diagnostics.isChecked():
            return False
        group, category, warning = self._log_groups[i] if i < len(self._log_groups) else (0, '', False)
        return (True, bool(group), category == 'activity_background', warning)[self.log_filter.currentIndex()]

    def _copy_activity_task(self):
        editor = self.log_panel.text_edit
        offset = editor.textCursor().position()
        # Match against the displayed tail, since the log widget caps blocks.
        remaining = editor.document().characterCount() - 1 - offset
        for i in reversed(range(len(self._activity_entries))):
            entry, technical = self._activity_entries[i]
            if not self._activity_visible(i, technical):
                continue
            remaining -= len(entry.encode('utf-16-le')) // 2 + 2
            if remaining <= 0:
                group = self._log_groups[i][0] if i < len(self._log_groups) else 0
                entries = [text for j, (text, flag) in enumerate(self._activity_entries)
                           if j == i or (group and j < len(self._log_groups) and self._log_groups[j][0] == group
                                         and (not flag or self.log_diagnostics.isChecked()))]
                QtWidgets.QApplication.clipboard().setText('\n\n'.join(entries))
                self.statusMessageChanged.emit('Copied' if self._en else '已复制活动记录')
                break

    def _refresh_activity_display(self) -> None:
        self.log_copy_raw.setEnabled(any(flag for _, flag in self._activity_entries))
        if not self.follow.isChecked() and self.sender() is self.follow:
            return
        self.copy_event.setEnabled(True)
        editor = self.log_panel.text_edit
        scroll = editor.verticalScrollBar().value()
        match = self.log_panel._current_match_index
        self.log_panel.set_text('\n\n'.join(
            entry for i, (entry, technical) in enumerate(self._activity_entries) if self._activity_visible(i, technical)
        ))
        if self.log_panel._matches and match >= 0:
            self.log_panel._current_match_index = min(match, len(self.log_panel._matches) - 1)
            self.log_panel._apply_highlights()
        elif not self.follow.isChecked():
            editor.verticalScrollBar().setValue(scroll)
        elif not self.log_panel.search_edit.text().strip():
            self.log_panel.text_edit.verticalScrollBar().setValue(self.log_panel.text_edit.verticalScrollBar().maximum())

    def _refresh_results_columns(self) -> None:
        widths = [
            max(scaled(self._theme, 72, minimum=60), 60),
            max(scaled(self._theme, 108, minimum=90), 90),
            max(scaled(self._theme, 230, minimum=180), 180),
            max(scaled(self._theme, 220, minimum=180), 180),
            max(scaled(self._theme, 320, minimum=240), 240),
            max(scaled(self._theme, 100, minimum=90), 90),
        ]
        for column, width in enumerate(widths):
            self.table_view.setColumnWidth(column, width)
