"""Compact device menu with detected cards and explicit multiple selection."""
from PySide6 import QtCore, QtWidgets

from ..algorithms.segmentation.devices import detected_cuda_devices, parse_device_spec


class SegmentationDeviceSelector(QtWidgets.QComboBox):
    selectionChanged = QtCore.Signal()

    def __init__(self, parent=None, *, devices=None):
        super().__init__(parent)
        self.setEditable(True)
        self.lineEdit().setReadOnly(True)
        self._selected = 'auto'
        self._keep_open = False
        self.addItem('Auto', 'auto')
        self.addItem('CPU', 'cpu')
        for card in detected_cuda_devices() if devices is None else devices:
            self.addItem(f"GPU {card['index']} · {card['name']} · {card['total_bytes'] / 1024 ** 3:g} GiB",
                         card['device'])
        self.view().pressed.connect(self._toggle)
        self.view().installEventFilter(self)
        self.currentIndexChanged.connect(lambda *_: self._sync_text())
        self.setValue('auto')

    def value(self):
        return self._selected

    def eventFilter(self, watched, event):
        if (watched is self.view() and event.type() == QtCore.QEvent.KeyPress
                and event.key() in {QtCore.Qt.Key_Space, QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter}):
            self._toggle(self.view().currentIndex())
            return True
        return super().eventFilter(watched, event)

    def setValue(self, value):
        specification = parse_device_spec(value)
        if specification.startswith('cuda:'):
            for index in specification[5:].split(','):
                device = 'cuda:' + index
                if self.findData(device) < 0:
                    self.addItem(f'GPU {index}', device)
        self._selected = specification
        self._sync_checks()

    def _toggle(self, index):
        selected = self.itemData(index.row())
        self._keep_open = selected.startswith('cuda:')
        if selected in {'auto', 'cpu'}:
            self._selected = selected
        else:
            chosen = set(self._selected[5:].split(',')) if self._selected.startswith('cuda:') else set()
            number = selected[5:]
            chosen.symmetric_difference_update({number})
            self._selected = ('cuda:' + ','.join(sorted(chosen, key=int))) if chosen else 'auto'
        self._sync_checks()
        self.selectionChanged.emit()

    def _sync_checks(self):
        selected = ({'cuda:' + x for x in self._selected[5:].split(',')}
                    if self._selected.startswith('cuda:') else {self._selected})
        for index in range(self.count()):
            item = self.model().item(index)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setData(QtCore.Qt.Checked if self.itemData(index) in selected else QtCore.Qt.Unchecked,
                         QtCore.Qt.CheckStateRole)
        self._sync_text()

    def _sync_text(self):
        if self._selected in {'auto', 'cpu'}:
            text = 'Auto' if self._selected == 'auto' else 'CPU'
        else:
            text = 'GPU ' + ', '.join(self._selected[5:].split(','))
        self.lineEdit().setText(text)

    def hidePopup(self):
        if self._keep_open:
            self._keep_open = False
            return
        super().hidePopup()
        self._sync_text()
