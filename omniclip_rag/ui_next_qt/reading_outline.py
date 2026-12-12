from bisect import bisect_right
from pathlib import Path

from PySide6 import QtCore, QtWidgets


class ReadingOutline(QtWidgets.QWidget):
    def __init__(self, panel, en):
        super().__init__()
        self.panel = panel
        self.en = en
        self.lines = []
        self.nodes = []
        self.toggle = QtWidgets.QPushButton('Outline' if en else '目录')
        self.toggle.setCheckable(True)
        panel.header_layout.insertWidget(0, self.toggle)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        panel.layout().removeWidget(panel.text_edit)
        panel.layout().insertWidget(1, self.splitter, 1)
        self.splitter.addWidget(self)
        self.splitter.addWidget(panel.text_edit)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setCollapsible(1, False)
        self.splitter.setSizes([240, 720])
        self.hide()
        self.toggle.toggled.connect(self.setVisible)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 3, 0)
        self.filter = QtWidgets.QLineEdit()
        self.filter.setClearButtonEnabled(True)
        self.filter.setPlaceholderText('Find in outline' if en else '搜索目录')
        layout.addWidget(self.filter)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        layout.addWidget(self.tree)
        self.tree.currentItemChanged.connect(self.jump)
        self.tree.itemClicked.connect(self.jump)
        self.filter.textChanged.connect(self.search)
        panel.text_edit.verticalScrollBar().valueChanged.connect(self.sync)

    def jump(self, item, *_):
        if item:
            self.panel.scroll_to_line(item.data(0, QtCore.Qt.ItemDataRole.UserRole))

    def sync(self):
        if not self.isVisible() or not self.lines:
            return
        line = self.panel.text_edit.firstVisibleBlock().blockNumber() + 1
        i = max(0, bisect_right(self.lines, line) - 1)
        with QtCore.QSignalBlocker(self.tree):
            self.tree.setCurrentItem(self.nodes[i])

    def search(self):
        needle = self.filter.text().casefold()
        for item in self.nodes:
            item.setHidden(needle not in item.toolTip(0).casefold())
        for item in reversed(self.nodes):
            if not item.isHidden() and item.parent():
                item.parent().setHidden(False)
                if needle:
                    item.parent().setExpanded(True)

    def rebuild(self, sections):
        expanded = {item.toolTip(0) for item in self.nodes if item.isExpanded()}
        self.lines.clear()
        self.nodes.clear()
        self.tree.clear()
        roots = {}

        def add(parent, label, line, detail):
            node = QtWidgets.QTreeWidgetItem(parent, [label])
            node.setToolTip(0, detail)
            node.setData(0, QtCore.Qt.ItemDataRole.UserRole, line)
            self.lines.append(line)
            self.nodes.append(node)
            node.setExpanded(detail in expanded or parent is self.tree)
            return node

        for section in sections:
            vault = section['vault']
            if vault not in roots:
                roots[vault] = add(self.tree, Path(vault).name or ('Sources' if self.en else '来源'),
                                   section['line'], vault)
            label = section['display']
            detail = f"{vault} / {section['source_path']} / {label}"
            page = add(roots[vault], label, section['line'], detail)
            for i, line in enumerate(section['fragment_lines'], 1):
                title = ('Snippet ' if self.en else '片段 ') + str(i)
                add(page, title, line, detail + ' / ' + title)
        self.search()
