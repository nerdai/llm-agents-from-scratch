"""Utils for llm_agents_from_scratch."""

from importlib.util import find_spec
from xml.sax.saxutils import escape

from llm_agents_from_scratch.errors import MissingExtraError


def _is_installed(package: str) -> bool:
    """Whether `package` can be imported.

    `find_spec` imports the parents of a dotted name such as
    `google.genai`, and raises rather than returning None when a parent
    is missing.
    """
    try:
        return find_spec(package) is not None
    except ModuleNotFoundError:
        return False


def check_extra_was_installed(extra: str, packages: str | list[str]) -> None:
    """Checks if extra is installed.

    Raises:
        MissingExtraError: If any of packages is not available, indicating
            that the specified extra has not been installed.
    """
    packages = [packages] if isinstance(packages, str) else packages
    if not all(_is_installed(p) for p in packages):
        msg = (
            f"The `{extra}` extra is required for this function. "
            "Install with `pip install "
            f"llm-agents-from-scratch[{extra}]`."
        )
        raise MissingExtraError(msg)


def xml_escape(text: str) -> str:
    """Escape text for use inside an XML element."""
    return escape(text)


def xml_escape_attr(text: str) -> str:
    """Escape text for use inside a double-quoted XML attribute."""
    return escape(text, {'"': "&quot;"})
