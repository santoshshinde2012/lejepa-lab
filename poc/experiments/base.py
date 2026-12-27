"""The contract every experiment follows."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar


class Experiment(ABC):
    """Asks one question. Knows nothing about files, charts or the command line."""

    name: ClassVar[str]  # also the name of the results file

    def __init__(self, threads: int) -> None:
        self._threads = threads

    @abstractmethod
    def run(self) -> Any:
        """Return JSON-friendly results."""
