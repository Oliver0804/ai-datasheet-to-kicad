"""Application entry point."""

import sys

from PySide6.QtWidgets import QApplication

from llmediter.gui.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("ai-datasheet-to-kicad")
    app.setApplicationVersion("0.1.0")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
