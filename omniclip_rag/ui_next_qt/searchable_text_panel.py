from __future__ import annotations

import re

from PySide6 import QtCore, QtGui, QtWidgets

from .theme import ThemeState, scaled

_META_LINE_RE = re.compile(
    r'^(?:语义路径|来源|相关性|命中原因|所属知识库|页码|Semantic path|Source|Score|Reason|Vault|Page)\s*[:：]',
)
_FRAGMENT_HEADER_RE = re.compile(r'^\[\d+\s*/\s*\d+\]\s+')
_LIST_ITEM_RE = re.compile(r'^[ \t]*[-+*•][ \t]+')
_HEADING_RE = re.compile(r'^(#{1,6})\s+')


class _ReadingEditor(QtWidgets.QTextEdit):
    reading_width: int | None = None
    centered_reading: bool = False

    def wheelEvent(self, event):
        if event.modifiers() == QtCore.Qt.KeyboardModifier.ControlModifier and hasattr(self, 'zoom_reader'):
            self.zoom_reader(1 if event.angleDelta().y() > 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)

    def update_reading_margins(self) -> None:
        if self.reading_width is None or self.lineWrapMode() == self.LineWrapMode.NoWrap:
            self.setViewportMargins(0, 0, 0, 0)
            return
        extra = max(0, self.width() - self.reading_width)
        if self.centered_reading and extra > 0:
            left = extra // 2
            right = extra - left
            self.setViewportMargins(left, 0, right, 0)
        else:
            left = min(extra // 4, 16) if extra > 32 else 0
            right = max(0, extra - left)
            self.setViewportMargins(left, 0, right, 0)

    def resizeEvent(self, event):
        self.update_reading_margins()
        super().resizeEvent(event)
        self.update_scroll_margin()

    def update_scroll_margin(self):
        # Leave enough scroll range to put even the final heading at the top.
        frame = self.document().rootFrame()
        fmt = frame.frameFormat()
        target = max(0, self.viewport().height())
        if int(fmt.bottomMargin()) != target:
            blocker = QtCore.QSignalBlocker(self.document())
            try:
                fmt.setBottomMargin(target)
                frame.setFrameFormat(fmt)
            finally:
                del blocker

    def firstVisibleBlock(self):
        return self.cursorForPosition(QtCore.QPoint(4, 4)).block()

    def scroll_block_to_top(self, block: QtGui.QTextBlock) -> None:
        if not block.isValid():
            return
        rect = self.document().documentLayout().blockBoundingRect(block)
        vbar = self.verticalScrollBar()
        if vbar is not None:
            vbar.setValue(round(rect.top()))

    def align_block_to_top(self, block: QtGui.QTextBlock) -> None:
        self.setTextCursor(QtGui.QTextCursor(block))
        self.scroll_block_to_top(block)

    def apply_reading_typography(self, *, reading_mode: bool = False, scale_percent: int = 100) -> None:
        """Apply display-only block line-height, paragraph spacing, and list hanging indents.

        Never modifies document text, never emits textChanged, and never pollutes undo stack.
        Skipped automatically on very large documents (>500k chars) to keep load instant.
        """
        self.update_scroll_margin()
        document = self.document()
        if document.characterCount() > 500_000:
            return
        metrics = QtGui.QFontMetricsF(document.defaultFont())
        scale = max(scale_percent / 100.0, 0.8)
        body_lh = 158.0 if reading_mode else 145.0
        heading_lh = 132.0
        code_lh = 118.0
        para_bottom = round((5.0 if reading_mode else 2.5) * scale, 1)
        heading_top = round((8.0 if reading_mode else 5.0) * scale, 1)
        heading_bottom = round((4.0 if reading_mode else 2.5) * scale, 1)
        quote_indent = round((14.0 if reading_mode else 10.0) * scale, 1)

        prev_undo = document.isUndoRedoEnabled()
        blocker = QtCore.QSignalBlocker(document)
        try:
            document.setUndoRedoEnabled(False)
            cursor = QtGui.QTextCursor(document)
            cursor.beginEditBlock()
            in_code = False
            block = document.firstBlock()
            is_first = True
            while block.isValid():
                text = block.text()
                stripped = text.lstrip()
                is_fence = stripped.startswith(('~~~', '```'))
                code_line = in_code or is_fence
                if is_fence:
                    in_code = not in_code

                fmt = QtGui.QTextBlockFormat()
                if code_line:
                    fmt.setLineHeight(code_lh, QtGui.QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
                    fmt.setTopMargin(0.0)
                    fmt.setBottomMargin(0.0)
                    fmt.setLeftMargin(round(8.0 * scale, 1))
                else:
                    heading_match = _HEADING_RE.match(text)
                    is_heading = bool(heading_match) or text.startswith(('笔记片段', 'Note fragment '))
                    if is_heading:
                        fmt.setLineHeight(heading_lh, QtGui.QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
                        fmt.setTopMargin(0.0 if is_first else heading_top)
                        fmt.setBottomMargin(heading_bottom)
                    else:
                        fmt.setLineHeight(body_lh, QtGui.QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
                        fmt.setTopMargin(0.0)
                        fmt.setBottomMargin(para_bottom if stripped else 0.0)

                    list_match = _LIST_ITEM_RE.match(text)
                    if list_match:
                        width = metrics.horizontalAdvance(list_match.group(), document.defaultTextOption())
                        fmt.setLeftMargin(width)
                        fmt.setTextIndent(-width)
                    elif stripped.startswith('>'):
                        fmt.setLeftMargin(quote_indent)

                cursor.setPosition(block.position())
                cursor.setBlockFormat(fmt)
                is_first = False
                block = block.next()
            cursor.endEditBlock()
        finally:
            document.setUndoRedoEnabled(prev_undo)
            del blocker

    def indent_lists(self):
        self.apply_reading_typography(reading_mode=bool(self.centered_reading))


class _ReadingHighlighter(QtGui.QSyntaxHighlighter):
    def __init__(self, document, color, *, muted_color: str = '', accent_color: str = '', code_bg: str = ''):
        super().__init__(document)
        self.color = color
        self.muted_color = muted_color or color
        self.accent_color = accent_color or color
        self.code_bg = code_bg
        self.headings = ()
        self.reading = False
        self.base_point_size = 11

    def highlightBlock(self, text):
        stripped = text.lstrip()
        if self.reading:
            fence = stripped.startswith(('~~~', chr(96) * 3))
            code = self.previousBlockState() == 1
            self.setCurrentBlockState(int(code != fence))
            if code or fence:
                fmt = QtGui.QTextCharFormat()
                fmt.setFontFamilies([QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont).family()])
                if self.code_bg:
                    fmt.setBackground(QtGui.QColor(self.code_bg))
                self.setFormat(0, self.currentBlock().length() - 1, fmt)
                return
            if stripped.startswith('>'):
                fmt = QtGui.QTextCharFormat()
                fmt.setForeground(QtGui.QColor(self.muted_color))
                self.setFormat(0, self.currentBlock().length() - 1, fmt)
            if len(text) < 8192:
                for match in re.finditer(r'\*\*[^*]+\*\*|\[[^\]]+\](?:\([^)]+\))?', text):
                    fmt = QtGui.QTextCharFormat()
                    if match.group().startswith('*'):
                        fmt.setFontWeight(QtGui.QFont.Weight.Bold)
                    else:
                        fmt.setFontUnderline(True)
                        fmt.setForeground(QtGui.QColor(self.accent_color))
                    start = len(text[:match.start()].encode('utf-16-le')) // 2
                    self.setFormat(start, len(match.group().encode('utf-16-le')) // 2, fmt)
        else:
            self.setCurrentBlockState(0)

        if _META_LINE_RE.match(text):
            fmt = QtGui.QTextCharFormat()
            fmt.setForeground(QtGui.QColor(self.muted_color))
            self.setFormat(0, self.currentBlock().length() - 1, fmt)
            return

        if _FRAGMENT_HEADER_RE.match(text):
            fmt = QtGui.QTextCharFormat()
            fmt.setFontWeight(QtGui.QFont.Weight.DemiBold)
            fmt.setForeground(QtGui.QColor(self.color))
            self.setFormat(0, self.currentBlock().length() - 1, fmt)
            return

        heading_match = _HEADING_RE.match(text)
        if heading_match:
            level = len(heading_match.group(1))
            fmt = QtGui.QTextCharFormat()
            fmt.setFontWeight(QtGui.QFont.Weight.Bold if level == 1 else QtGui.QFont.Weight.DemiBold)
            fmt.setForeground(QtGui.QColor(self.color))
            if level == 1:
                fmt.setFontPointSize(max(self.base_point_size + 2, 11))
            elif level == 2:
                fmt.setFontPointSize(max(self.base_point_size + 1, 10))
            self.setFormat(0, self.currentBlock().length() - 1, fmt)
            return

        if text.startswith(('笔记片段', 'Note fragment ')) or text in self.headings:
            fmt = QtGui.QTextCharFormat()
            fmt.setFontWeight(QtGui.QFont.Weight.DemiBold)
            fmt.setForeground(QtGui.QColor(self.accent_color))
            self.setFormat(0, self.currentBlock().length() - 1, fmt)


class _TimestampHighlighter(QtGui.QSyntaxHighlighter):
    def __init__(self, document, color):
        super().__init__(document)
        self.color = color

    def highlightBlock(self, text):
        prefix = re.match(r'^(?:#\d+  )?\d{2}:\d{2}:\d{2}  ', text)
        if prefix:
            fmt = QtGui.QTextCharFormat()
            fmt.setForeground(QtGui.QColor(self.color))
            self.setFormat(0, prefix.end(), fmt)
            fmt.setFontWeight(QtGui.QFont.Weight.DemiBold)
            fmt.clearForeground()
            self.setFormat(prefix.end(), self.currentBlock().length() - 1 - prefix.end(), fmt)


class SearchableTextPanel(QtWidgets.QWidget):
    def __init__(self, *, empty_text: str, theme: ThemeState, tr, log: bool = False, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._tr = tr
        self._active_search = ''
        self._matches: list[tuple[int, int]] = []
        self._current_match_index = -1
        self._empty_text = empty_text
        self._zoom = 0
        self._reading_actions = []
        self._reading_buttons = []
        self._original = ''
        self._reading = False
        self.populate_context_menu = None
        self._highlighter = None
        self._timestamps = None
        self._applied_font_state: tuple[object, ...] | None = None

        root_layout = QtWidgets.QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(scaled(theme, 8, minimum=6))

        self.header_widget = QtWidgets.QWidget(self)
        self.header_layout = QtWidgets.QHBoxLayout(self.header_widget)
        self.header_layout.setContentsMargins(0, 0, 0, 0)
        self.header_layout.setSpacing(scaled(theme, 8, minimum=6))
        self.header_widget.setVisible(False)
        root_layout.addWidget(self.header_widget)

        self.text_edit = QtWidgets.QPlainTextEdit(self) if log else _ReadingEditor(self)
        self.text_edit.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.text_edit.customContextMenuRequested.connect(self._show_menu)
        self.text_edit.setObjectName('SearchableTextBody')
        self.text_edit.setReadOnly(True)
        self.text_edit.setPlainText(empty_text)
        self.text_edit.setLineWrapMode(self.text_edit.LineWrapMode.WidgetWidth)
        root_layout.addWidget(self.text_edit, 1)

        footer = QtWidgets.QWidget(self)
        footer_layout = QtWidgets.QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(scaled(theme, 6, minimum=5))
        root_layout.addWidget(footer)

        self.footer_layout = footer_layout
        footer_layout.addStretch(1)

        self.search_status_label = QtWidgets.QLabel(self._tr('text_search_empty'), footer)
        self.search_status_label.setProperty('role', 'muted')
        footer_layout.addWidget(self.search_status_label)

        self.search_edit = QtWidgets.QLineEdit(footer)
        self.search_edit.setObjectName('InlineSearchInput')
        self.search_edit.setMinimumWidth(220)
        self.search_edit.installEventFilter(self)
        self.search_edit.textEdited.connect(lambda _: self._reset_search_state(reapply=False))
        footer_layout.addWidget(self.search_edit)

        self.search_button = QtWidgets.QPushButton(self._tr('text_search_button'), footer)
        self.search_button.setProperty('variant', 'secondary')
        self.search_button.clicked.connect(self.find_text)
        footer_layout.addWidget(self.search_button)

        self.next_button = QtWidgets.QPushButton(self._tr('text_search_next'), footer)
        self.next_button.setProperty('variant', 'secondary')
        self.next_button.clicked.connect(self.find_next)
        footer_layout.addWidget(self.next_button)

    def add_footer_action(self, label, callback):
        button = QtWidgets.QPushButton(label, self)
        button.setProperty('variant', 'secondary')
        button.clicked.connect(callback)
        self.footer_layout.insertWidget(len(self._reading_actions), button)
        self._reading_actions.append((label, callback))
        self._reading_buttons.append(button)
        return button

    def compact_footer(self, compact, en):
        if not hasattr(self, 'zoom_menu'):
            self.zoom_menu = QtWidgets.QPushButton('Zoom' if en else '字号')
            self.zoom_menu.setProperty('variant', 'secondary')
            menu = QtWidgets.QMenu(self.zoom_menu)
            for label, callback in self._reading_actions[:3]:
                menu.addAction(label, callback)
            self.zoom_menu.setMenu(menu)
            self.footer_layout.insertWidget(0, self.zoom_menu)
        self.zoom_menu.setVisible(compact)
        for button in self._reading_buttons[:3]:
            button.setVisible(not compact)
        self.search_edit.setMinimumWidth(90 if compact else 180)

    def enable_timestamps(self):
        self._timestamps = _TimestampHighlighter(self.text_edit.document(), self._theme.colors['muted'])

    def enable_reading_tools(self):
        self.text_edit.setAcceptRichText(False)
        self._highlighter = _ReadingHighlighter(
            self.text_edit.document(),
            self._theme.colors['ink'],
            muted_color=self._theme.colors['muted'],
            accent_color=self._theme.colors['accent_dark'],
            code_bg=self._theme.colors['soft_2'],
        )
        self._highlighter.headings = (self._tr('preview_excerpt_label'), self._tr('preview_full_label'))
        self.add_footer_action(self._tr('reader_smaller'), lambda: self._adjust_zoom(-1))
        self.add_footer_action(self._tr('reader_larger'), lambda: self._adjust_zoom(1))
        self.add_footer_action(self._tr('reader_reset'), lambda: self._adjust_zoom(0))
        self._apply_reading_font()

    def add_reading_switch(self, en):
        self._en = en
        self.text_edit.zoom_reader = self._adjust_zoom
        self.read_button = QtWidgets.QPushButton('Reading view' if en else '阅读视图')
        self.read_button.setCheckable(True)
        self.read_button.setProperty('variant', 'secondary')
        self.read_button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)
        self.header_layout.addWidget(self.read_button)
        has_stretch = any(
            self.header_layout.itemAt(i).spacerItem() is not None
            for i in range(self.header_layout.count())
        )
        if not has_stretch:
            self.header_layout.addStretch(1)
        self.set_header_visible(True)

        def switch(enabled):
            anchor = self._capture_view_anchor()
            saved_search = self._active_search
            saved_match_index = self._current_match_index
            self._reading = bool(enabled)
            self.set_text(self._original or self.text_edit.toPlainText(), navigate_search=False)
            self._apply_reading_font()
            if saved_search and self._matches:
                self._current_match_index = min(max(saved_match_index, 0), len(self._matches) - 1)
                self._apply_highlights(navigate=False)
            self._restore_view_anchor(anchor, restore_selection=True, preserve_scroll_if_unchanged=False)
        self.read_button.toggled.connect(switch)

    def _capture_view_anchor(self) -> dict[str, object]:
        cursor = self.text_edit.textCursor()
        vbar = self.text_edit.verticalScrollBar()
        doc = self.text_edit.document()
        top_cursor = self.text_edit.cursorForPosition(QtCore.QPoint(4, 4))
        top_rect_y = self.text_edit.cursorRect(top_cursor).top()
        has_sel = cursor.hasSelection()
        return {
            'char_pos': max(top_cursor.position(), 0),
            'block_no': max(top_cursor.blockNumber(), 0),
            'in_block': max(top_cursor.positionInBlock(), 0),
            'top_rect_y': int(top_rect_y),
            'char_count': doc.characterCount(),
            'old_text': self.text_edit.toPlainText(),
            'point_size': self.text_edit.font().pointSize(),
            'reading_width': getattr(self.text_edit, 'reading_width', None),
            'reading_mode': bool(self._reading),
            'has_selection': has_sel,
            'sel_start': cursor.selectionStart(),
            'sel_end': cursor.selectionEnd(),
            'sel_text': cursor.selectedText() if has_sel else '',
            'scroll_value': vbar.value() if vbar is not None else 0,
        }

    def _restore_view_anchor(
        self,
        anchor: dict[str, object],
        *,
        restore_selection: bool = True,
        preserve_scroll_if_unchanged: bool = True,
    ) -> None:
        doc = self.text_edit.document()
        max_pos = max(doc.characterCount() - 1, 0)
        if restore_selection and anchor.get('has_selection'):
            new_text = self.text_edit.toPlainText()
            old_text = str(anchor.get('old_text') or '')
            sel_start = min(max(int(anchor.get('sel_start') or 0), 0), max_pos)
            sel_end = min(max(int(anchor.get('sel_end') or 0), 0), max_pos)
            raw_sel_text = str(anchor.get('sel_text') or '')
            sel_text_plain = raw_sel_text.replace('\u2029', '\n')
            mapped_range: tuple[int, int] | None = None
            if old_text == new_text:
                mapped_range = (sel_start, sel_end)
            elif raw_sel_text:
                probe_sel = QtGui.QTextCursor(doc)
                probe_sel.setPosition(sel_start)
                probe_sel.setPosition(sel_end, QtGui.QTextCursor.MoveMode.KeepAnchor)
                if probe_sel.selectedText() == raw_sel_text:
                    mapped_range = (sel_start, sel_end)
                elif (
                    sel_text_plain
                    and old_text.count(sel_text_plain) == 1
                    and new_text.count(sel_text_plain) == 1
                ):
                    py_idx = new_text.find(sel_text_plain)
                    qt_start = len(new_text[:py_idx].encode('utf-16-le')) // 2
                    qt_end = qt_start + (len(sel_text_plain.encode('utf-16-le')) // 2)
                    if 0 <= qt_start <= qt_end <= max_pos:
                        mapped_range = (qt_start, qt_end)
            cursor = self.text_edit.textCursor()
            if mapped_range is not None:
                cursor.setPosition(mapped_range[0])
                cursor.setPosition(mapped_range[1], QtGui.QTextCursor.MoveMode.KeepAnchor)
                if cursor.selectedText() != raw_sel_text:
                    cursor.clearSelection()
            else:
                cursor.clearSelection()
            self.text_edit.setTextCursor(cursor)
        elif not anchor.get('has_selection'):
            cursor = self.text_edit.textCursor()
            if cursor.hasSelection():
                cursor.clearSelection()
                self.text_edit.setTextCursor(cursor)

        vbar = self.text_edit.verticalScrollBar()
        if vbar is None:
            return

        layout_unchanged = (
            preserve_scroll_if_unchanged
            and doc.characterCount() == int(anchor.get('char_count') or 0)
            and self.text_edit.font().pointSize() == int(anchor.get('point_size') or 0)
            and getattr(self.text_edit, 'reading_width', None) == anchor.get('reading_width')
            and bool(self._reading) == bool(anchor.get('reading_mode'))
        )
        if layout_unchanged:
            vbar.setValue(int(anchor.get('scroll_value') or 0))
            return

        if doc.characterCount() == int(anchor.get('char_count') or 0):
            target_pos = min(max(int(anchor.get('char_pos') or 0), 0), max_pos)
        else:
            block = doc.findBlockByNumber(int(anchor.get('block_no') or 0))
            if block.isValid():
                offset = min(int(anchor.get('in_block') or 0), max(block.length() - 1, 0))
                target_pos = min(max(block.position() + offset, 0), max_pos)
            else:
                target_pos = min(max(int(anchor.get('char_pos') or 0), 0), max_pos)

        probe = QtGui.QTextCursor(doc)
        probe.setPosition(target_pos)
        current_y = self.text_edit.cursorRect(probe).top()
        target_y = int(anchor.get('top_rect_y') or 0)
        new_scroll = vbar.value() + (current_y - target_y)
        vbar.setValue(max(vbar.minimum(), min(vbar.maximum(), int(round(new_scroll)))))

    def _adjust_zoom(self, delta):
        anchor = self._capture_view_anchor()
        self._zoom = max(-3, min(12, self._zoom + delta)) if delta else 0
        self._apply_reading_font()
        self._restore_view_anchor(anchor, restore_selection=True)

    def _apply_reading_font(self):
        font = QtWidgets.QApplication.font()
        point_size = max(9, font.pointSize() + (1 if self._highlighter else 0) + self._zoom)
        font.setPointSize(point_size)
        font_state = (
            point_size,
            tuple(font.families()),
            bool(self._reading),
            int(self._theme.scale_percent),
            bool(self._highlighter is not None),
        )
        if self._applied_font_state == font_state:
            return
        self._applied_font_state = font_state
        self.text_edit.document().setDefaultFont(font)
        self.text_edit.setFont(font)
        self.text_edit.setStyleSheet(f'font-size: {point_size}pt;')
        if self._highlighter is not None:
            self._highlighter.base_point_size = point_size
            metrics = QtGui.QFontMetricsF(font)
            cjk_width = max(metrics.horizontalAdvance('中'), float(point_size) * 1.3)
            if self._reading:
                # ~46 full-width CJK characters per line for comfortable long-form reading
                target_width = int(round(cjk_width * 46))
                self.text_edit.reading_width = max(540, min(target_width, 940))
                self.text_edit.centered_reading = True
            else:
                # Generous column width in standard preview without cramping split panes
                target_width = int(round(cjk_width * 62))
                self.text_edit.reading_width = max(680, min(target_width, 1180))
                self.text_edit.centered_reading = False
            self.text_edit.apply_reading_typography(
                reading_mode=self._reading,
                scale_percent=self._theme.scale_percent,
            )
            self.text_edit.update_reading_margins()

    def _show_menu(self, point):
        menu = self.text_edit.createStandardContextMenu()
        menu.addSeparator()
        menu.addAction(self._tr('reader_copy_all'), lambda: QtWidgets.QApplication.clipboard().setText(self._original if self._reading else self.plain_text()))
        menu.addAction(self._tr('reader_wrap'), self._toggle_wrap)
        menu.addAction(self._tr('reader_find'), self.search_edit.setFocus)
        for label, callback in self._reading_actions:
            menu.addAction(label, callback)
        if self.populate_context_menu is not None:
            self.populate_context_menu(menu)
        menu.exec(self.text_edit.viewport().mapToGlobal(point))

    def _toggle_wrap(self):
        mode = self.text_edit.LineWrapMode
        self.text_edit.setLineWrapMode(mode.NoWrap if self.text_edit.lineWrapMode() == mode.WidgetWidth else mode.WidgetWidth)
        if hasattr(self.text_edit, 'update_reading_margins'):
            self.text_edit.update_reading_margins()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if watched is self.search_edit and event.type() == QtCore.QEvent.Type.KeyPress:
            key = event.key()
            if key in (QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                query = self.search_edit.text().strip()
                if not query:
                    self.find_text()
                    return True
                if self._active_search == query and self._matches:
                    if event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
                        self.find_previous()
                    else:
                        self.find_next()
                else:
                    self.find_text()
                return True
            if key == QtCore.Qt.Key.Key_Escape:
                self.search_edit.clearFocus()
                self.text_edit.setFocus()
                return True
        return super().eventFilter(watched, event)

    def set_theme(self, theme: ThemeState) -> None:
        self._theme = theme
        anchor = self._capture_view_anchor()
        self._apply_reading_font()
        if self._highlighter is not None:
            self._highlighter.color = theme.colors['ink']
            self._highlighter.muted_color = theme.colors['muted']
            self._highlighter.accent_color = theme.colors['accent_dark']
            self._highlighter.code_bg = theme.colors['soft_2']
            self._highlighter.rehighlight()
        if self._timestamps is not None:
            self._timestamps.color = theme.colors['muted']
            self._timestamps.rehighlight()
        self._apply_highlights(navigate=False)
        self._restore_view_anchor(anchor, restore_selection=True)

    def set_header_visible(self, visible: bool) -> None:
        self.header_widget.setVisible(visible)

    def set_text(self, text_value: str, *, navigate_search: bool = True) -> None:
        if self._highlighter:
            self._original = text_value
            if hasattr(self, 'read_button'):
                too_large = len(text_value) > 500_000
                self.read_button.setEnabled(not too_large)
                if too_large:
                    self.read_button.setText('Large text · source' if self._en else '大文本 · 原文')
                else:
                    self.read_button.setText(('Source' if self._en else '查看原文') if self._reading else ('Reading view' if self._en else '阅读视图'))
            # Plain text only. Never interpret HTML or fetch a link/image.
            self._highlighter.reading = self._reading and len(text_value) <= 500_000
            if self._highlighter.reading:
                lines = text_value.split('\n')
                code = False
                for i, line in enumerate(lines):
                    if line.lstrip().startswith((chr(96) * 3, '~~~')):
                        code = not code
                    elif not code and len(line) < 8192:
                        line = re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'[Image · \1]', line)
                        line = re.sub(r'(?<!\!)\[([^\]]+)\]\([^)]+\)', r'[\1]', line)
                        lines[i] = '────────────' if line == '---' else line
                text_value = '\n'.join(lines)
        self.text_edit.setPlainText(text_value or self._empty_text)
        if self._highlighter:
            self.text_edit.apply_reading_typography(
                reading_mode=self._reading,
                scale_percent=self._theme.scale_percent,
            )
        self._reset_search_state(reapply=bool(self._active_search), navigate=navigate_search)

    def append_text(self, text_value: str) -> None:
        if self.text_edit.document().isEmpty() or (self.text_edit.blockCount() == 1 and self.text_edit.toPlainText() == self._empty_text):
            self.set_text(text_value)
            return
        scrollbar = self.text_edit.verticalScrollBar()
        position = scrollbar.value()
        follow = position == scrollbar.maximum() and not self._active_search
        match_index = self._current_match_index
        self.text_edit.appendPlainText(text_value)
        if self._active_search:
            self._matches = self._match_offsets(self._active_search)
            self._current_match_index = min(max(match_index, 0), len(self._matches) - 1)
            self._apply_highlights(navigate=False)
        scrollbar.setValue(scrollbar.maximum() if follow else position)

    def plain_text(self) -> str:
        text_value = self.text_edit.toPlainText()
        return '' if text_value == self._empty_text else text_value

    def clear(self) -> None:
        self.set_text(self._empty_text)

    def find_text(self, *, navigate: bool = True) -> None:
        query = self.search_edit.text().strip()
        if not query:
            self._reset_search_state(reapply=False)
            self.search_status_label.setText(self._tr('text_search_empty'))
            return
        self._active_search = query
        self._matches = self._match_offsets(query)
        self._current_match_index = 0 if self._matches else -1
        self._apply_highlights(navigate=navigate)

    def find_previous(self):
        if not self._matches or self.search_edit.text().strip() != self._active_search:
            self.find_text()
        if self._matches:
            self._current_match_index = (self._current_match_index - 1) % len(self._matches)
            self._apply_highlights()

    def find_next(self) -> None:
        query = self.search_edit.text().strip()
        if not query:
            self.search_status_label.setText(self._tr('text_search_empty'))
            return
        if not self._matches or query != self._active_search:
            self.find_text()
            return
        self._current_match_index = (self._current_match_index + 1) % len(self._matches)
        self._apply_highlights()

    def scroll_to_line(self, line_no: int) -> None:
        block = self.text_edit.document().findBlockByNumber(max(line_no - 1, 0))
        if not block.isValid():
            return
        self.text_edit.align_block_to_top(block)

    def highlight_line_range(self, start_line: int, end_line: int | None = None) -> None:
        doc = self.text_edit.document()
        start_block = doc.findBlockByNumber(max(int(start_line) - 1, 0))
        if not start_block.isValid():
            self.clear_target_highlight()
            return
        resolved_end = max(int(end_line) if end_line is not None else int(start_line), int(start_line))
        self._target_highlight_range = (int(start_line), resolved_end)
        self._apply_highlights(navigate=False)

    def clear_target_highlight(self) -> None:
        if getattr(self, '_target_highlight_range', None) is not None:
            self._target_highlight_range = None
            self._apply_highlights(navigate=False)

    def _target_extra_selections(self) -> list[QtWidgets.QTextEdit.ExtraSelection]:
        target_range = getattr(self, '_target_highlight_range', None)
        if not target_range:
            return []
        start_line, _end_line = target_range
        block = self.text_edit.document().findBlockByNumber(max(start_line - 1, 0))
        if not block.isValid():
            return []
        cursor = QtGui.QTextCursor(block)
        selection = QtWidgets.QTextEdit.ExtraSelection()
        selection.cursor = cursor
        fmt = QtGui.QTextCharFormat()
        fmt.setBackground(QtGui.QColor(self._theme.colors['accent_soft']))
        fmt.setForeground(QtGui.QColor(self._theme.colors['accent_dark']))
        fmt.setProperty(QtGui.QTextFormat.Property.FullWidthSelection, True)
        selection.format = fmt
        return [selection]

    def _reset_search_state(self, *, reapply: bool, navigate: bool = True) -> None:
        self._active_search = ''
        self._matches = []
        self._current_match_index = -1
        self._target_highlight_range = None
        self.search_status_label.setText(self._tr('text_search_empty'))
        if reapply and self.search_edit.text().strip():
            self.find_text(navigate=navigate)
        else:
            self.text_edit.setExtraSelections([])

    def _match_offsets(self, needle: str) -> list[tuple[int, int]]:
        document = self.text_edit.document()
        matches: list[tuple[int, int]] = []
        cursor = document.find(needle)
        while not cursor.isNull():
            matches.append((cursor.selectionStart(), cursor.selectionEnd()))
            cursor = document.find(needle, cursor)
        return matches

    def _selection(self, start: int, end: int, *, background: str) -> QtWidgets.QTextEdit.ExtraSelection:
        cursor = self.text_edit.textCursor()
        cursor.setPosition(start)
        cursor.setPosition(end, QtGui.QTextCursor.MoveMode.KeepAnchor)
        selection = QtWidgets.QTextEdit.ExtraSelection()
        selection.cursor = cursor
        fmt = QtGui.QTextCharFormat()
        fmt.setBackground(QtGui.QColor(background))
        fmt.setForeground(QtGui.QColor(self._theme.colors['ink']))
        selection.format = fmt
        return selection

    def _apply_highlights(self, *, navigate: bool = True) -> None:
        target_selections = self._target_extra_selections()
        if not self._matches:
            self.text_edit.setExtraSelections(target_selections)
            if self.search_edit.text().strip():
                self.search_status_label.setText(self._tr('text_search_none'))
            return
        selections = [
            *target_selections,
            *(
                self._selection(start, end, background=self._theme.colors['accent_soft'])
                for start, end in self._matches
            ),
        ]
        current_index = max(self._current_match_index, 0)
        current_index = min(current_index, len(self._matches) - 1)
        current_start, current_end = self._matches[current_index]
        selections.append(self._selection(current_start, current_end, background=self._theme.colors['search_current_bg']))
        self.text_edit.setExtraSelections(selections)
        if navigate:
            cursor = self.text_edit.textCursor()
            cursor.setPosition(current_start)
            cursor.setPosition(current_end, QtGui.QTextCursor.MoveMode.KeepAnchor)
            self.text_edit.setTextCursor(cursor)
            self.text_edit.ensureCursorVisible()
        self.search_status_label.setText(self._tr('text_search_status', index=current_index + 1, total=len(self._matches)))
