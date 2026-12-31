"""Run one file operation with exclusive access to the document while Qt handles paint events."""

from __future__ import annotations

from PySide6.QtCore import QEventLoop, Qt, QThread, QTimer
from PySide6.QtWidgets import QDialog, QLabel, QProgressBar, QVBoxLayout
from shiboken6 import isValid

from . import collecting


class _Job(QThread):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.result = self.error = None

    def run(self):
        try:
            self.result = self.operation()
        except BaseException as error:  # noqa: BLE001 - re-raised on the GUI thread
            self.error = error


class _Progress(QDialog):
    def __init__(self, parent, message):
        super().__init__(parent)
        self.setWindowTitle("Refract")
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)
        self.setWindowModality(Qt.ApplicationModal)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(message))
        bar = QProgressBar()
        bar.setRange(0, 0)
        bar.setMinimumWidth(300)
        layout.addWidget(bar)

    def reject(self):
        # Escape must not dismiss the progress indicator during an atomic write.
        pass


def run_file_job(window, message, operation):
    """Keep the synchronous success/failure contract used by Close and Save As."""
    job = _Job(operation)
    loop = QEventLoop()
    job.finished.connect(loop.quit, Qt.QueuedConnection)
    progress = _Progress(window, message)
    delay = QTimer(progress)
    delay.setSingleShot(True)
    delay.timeout.connect(progress.show)
    enabled = window.isEnabled()
    focus = window.focusWidget()  # disabling the window takes it away
    window.setEnabled(False)
    collecting.hold()
    try:
        delay.start(180)
        job.start()
        loop.exec()
    finally:
        job.wait()
        collecting.release()
        delay.stop()
        progress.hide()
        progress.deleteLater()
        window.setEnabled(enabled)
        if focus is not None and isValid(focus) and window.focusWidget() is not focus:
            focus.setFocus()
    if job.error is not None:
        raise job.error
    return job.result
