from pathlib import Path

TEST4 = {"6bba_05b6850b", "6bba_05db0fb1", "44b6_0113de3b", "44b6_0b24845f"}


def read_movies(path):
    """Read an ordered movie list and reject empty input."""
    out = []
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and line not in out:
            out.append(line)
    if not out:
        raise ValueError(f"empty movie list: {path}")
    return out
