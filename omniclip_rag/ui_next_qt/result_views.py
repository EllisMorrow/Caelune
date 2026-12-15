"""Presentation-only controls. Hidden rows remain part of the export selection."""
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .query_table_model import result_key


class IncludeDelegate(QtWidgets.QStyledItemDelegate):
    def editorEvent(self, *args):
        # The workspace handles clicks across the whole cell.
        return False


class CardDelegate(QtWidgets.QStyledItemDelegate):
    def paint(self, painter, option, index):
        hit = index.model().hit_at(index.row())
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ''
        style = opt.widget.style()
        style.drawControl(QtWidgets.QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        viewport_rect = opt.widget.viewport().rect()
        # Use full available width to the right edge of the viewport in card mode
        full_rect = QtCore.QRect(opt.rect.left(), opt.rect.top(), max(opt.rect.width(), viewport_rect.right() - opt.rect.left()), opt.rect.height())
        rect = full_rect.intersected(viewport_rect).adjusted(12, 7, -14, -7)
        painter.setClipRect(rect)
        selected = bool(opt.state & QtWidgets.QStyle.StateFlag.State_Selected)
        base_color = opt.palette.highlightedText().color() if selected else opt.palette.text().color()

        title_font = QtGui.QFont(opt.font)
        title_font.setBold(True)
        body_font = QtGui.QFont(opt.font)
        meta_font = QtGui.QFont(opt.font)
        if meta_font.pointSize() > 8:
            meta_font.setPointSize(max(meta_font.pointSize() - 1, 8))

        title_metrics = QtGui.QFontMetrics(title_font)
        body_metrics = QtGui.QFontMetrics(body_font)
        meta_metrics = QtGui.QFontMetrics(meta_font)

        # Row 1: Score pill + bold title
        score_text = f'{hit.score:.1f}'
        pill_pad_x = 7
        pill_w = title_metrics.horizontalAdvance(score_text) + pill_pad_x * 2
        pill_h = title_metrics.height()
        pill_rect = QtCore.QRectF(rect.left(), rect.top(), pill_w, pill_h)
        pill_bg = QtGui.QColor(opt.palette.highlight().color() if not selected else opt.palette.base().color())
        pill_bg.setAlpha(190 if not selected else 160)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(pill_bg)
        painter.drawRoundedRect(pill_rect, 5, 5)
        painter.setPen(base_color)
        painter.setFont(title_font)
        painter.drawText(pill_rect, QtCore.Qt.AlignmentFlag.AlignCenter, score_text)

        title_left = int(rect.left() + pill_w + 10)
        title_avail = max(rect.right() - title_left, 20)
        painter.drawText(
            title_left,
            rect.top() + title_metrics.ascent(),
            title_metrics.elidedText(hit.title or '', QtCore.Qt.TextElideMode.ElideRight, title_avail),
        )

        # Row 2: Body snippet
        body = ' '.join((hit.preview_text or hit.display_text or hit.rendered_text or '')[:600].split())
        y_body = rect.top() + title_metrics.lineSpacing() + 3
        painter.setFont(body_font)
        painter.setPen(base_color)
        painter.setOpacity(0.92)
        painter.drawText(
            rect.left(),
            y_body + body_metrics.ascent(),
            body_metrics.elidedText(body, QtCore.Qt.TextElideMode.ElideRight, rect.width()),
        )

        # Row 3: Muted metadata
        source = '  ·  '.join(filter(None, (Path(hit.source_vault_path or '').name,
                                            hit.source_family, hit.reason, hit.anchor)))
        y_meta = y_body + body_metrics.lineSpacing() + 2
        painter.setFont(meta_font)
        painter.setOpacity(0.68)
        painter.drawText(
            rect.left(),
            y_meta + meta_metrics.ascent(),
            meta_metrics.elidedText(source, QtCore.Qt.TextElideMode.ElideRight, rect.width()),
        )
        painter.restore()


class ResultViews(QtWidgets.QWidget):
    def __init__(self, workspace):
        super().__init__(workspace.results_card)
        self.w = workspace
        self.model = workspace.results_model
        self.table = workspace.table_view
        en = workspace._language_code.startswith('en')
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(['Table', 'Compact', 'Cards'] if en else ['表格', '紧凑', '摘要卡片'])
        self.search = QtWidgets.QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText('Filter title, text, path, vault, format' if en else '在结果中筛选标题、正文、路径、库名或格式')
        self.selected = QtWidgets.QComboBox()
        self.selected.addItems(['All', 'Included', 'Excluded'] if en else ['全部', '已勾选', '未勾选'])
        self.minimum = QtWidgets.QSpinBox()
        self.minimum.setRange(0, 100)
        self.minimum.setPrefix('≥ ')
        self.minimum.setToolTip('Minimum score' if en else '仅筛选当前结果的相关性')
        self.summary = QtWidgets.QLabel()
        self.visible_button = QtWidgets.QPushButton()
        self.visible_button.setProperty('variant', 'secondary')
        self.en = en
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        for control in (self.mode, self.search, self.selected, self.minimum, self.summary, self.visible_button):
            layout.addWidget(control, int(control is self.search))
        self.card = CardDelegate(self.table)
        self.include = IncludeDelegate(self.table)
        self.table.setItemDelegateForColumn(1, self.include)
        self.card_sort = QtWidgets.QPushButton('Sort' if en else '排序')
        self.card_sort.setProperty('variant', 'secondary')
        menu = QtWidgets.QMenu(self.card_sort)
        for col in range(self.model.columnCount()):
            title = self.model.headerData(col, QtCore.Qt.Orientation.Horizontal)
            menu.addAction(title, lambda checked=False, column=col: workspace._sort_by_column(column))
        self.card_sort.setMenu(menu)
        self.card_sort.hide()
        layout.insertWidget(1, self.card_sort)
        self.mode.currentIndexChanged.connect(self.apply_mode)
        self.search.textChanged.connect(self.refresh)
        self.selected.currentIndexChanged.connect(self.refresh)
        self.minimum.valueChanged.connect(self.refresh)
        self.model.selectionChanged.connect(self.refresh)
        self.model.modelReset.connect(self.apply_mode)
        self.model.orderingChanged.connect(self.refresh)
        self.visible_button.clicked.connect(self.toggle_visible)
        self.space = QtGui.QShortcut(QtGui.QKeySequence('Space'), self.table)
        self.space.setContext(QtCore.Qt.ShortcutContext.WidgetShortcut)
        self.space.activated.connect(self.toggle_current)
        self.table.viewport().installEventFilter(self)
        self.refresh()

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Type.Resize and self.mode.currentIndex() == 2:
            self.table.viewport().update()
        return False

    def toggle_current(self):
        row = self.table.currentIndex().row()
        if row >= 0 and not self.table.isRowHidden(row):
            self.w._handle_table_clicked(self.model.index(row, 1))

    def apply_mode(self):
        mode = self.mode.currentIndex()
        table = self.table
        cards = mode == 2
        self.card_sort.setVisible(cards)
        table.horizontalHeader().setVisible(not cards)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff if cards else QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        if cards:
            table.horizontalScrollBar().setValue(0)
        table.clearSpans()
        table.setItemDelegateForColumn(2, self.card if cards else None)
        height = table.fontMetrics().lineSpacing()
        table.verticalHeader().setDefaultSectionSize(height * 3 + 24 if cards else height + (8 if mode else 18))
        header = table.horizontalHeader()
        header.setStretchLastSection(cards)
        if cards:
            for row in range(self.model.rowCount()):
                table.setSpan(row, 2, 1, self.model.columnCount() - 2)
        self.refresh()

    def refresh(self):
        needle = self.search.text().strip().casefold()
        checked = {result_key(h) for h in self.model.selected_hits()}
        self.visible = set()
        for row, hit in enumerate(self.model.hits()):
            key = result_key(hit)
            show = (hit.score >= self.minimum.value() or not self.minimum.value())
            show &= self.selected.currentIndex() in (0, 1 if key in checked else 2)
            if show and needle:
                show = any(needle in (value or '').casefold() for value in (
                    hit.title, hit.anchor, hit.source_family, hit.source_vault_path, hit.source_path,
                    hit.preview_text, hit.display_text or hit.rendered_text))
            self.table.setRowHidden(row, not show)
            if show:
                self.visible.add(key)
        hidden = len(checked - self.visible)
        label = 'hidden selected' if self.en else '隐藏已选'
        self.summary.setVisible(bool(needle or self.minimum.value() or self.selected.currentIndex()))
        self.visible_button.setVisible(not self.summary.isHidden())
        self.summary.setText(f'{len(self.visible)}/{self.model.rowCount()} · {label} {hidden}')
        self.visible_button.setEnabled(bool(self.visible))
        labels = ('Include visible', 'Exclude visible') if self.en else ('勾选可见', '取消可见')
        self.visible_button.setText(labels[self.visible <= checked])
        if not self.visible and self.model.rowCount():
            self.summary.setText(self.summary.text() + (' · Clear filters' if self.en else ' · 请放宽筛选'))

    def toggle_visible(self):
        checked = {result_key(h) for h in self.model.selected_hits()}
        self.model.set_selected_chunk_ids(checked - self.visible if self.visible <= checked else checked | self.visible)
