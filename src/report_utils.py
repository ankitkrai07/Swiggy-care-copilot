"""Small helper used by the report scripts to turn tables into Markdown."""

import pandas as pd


def to_md(table, index=True, digits=3):
    """Return a DataFrame or Series as a Markdown table.

    Written by hand because DataFrame.to_markdown turns whole-number columns
    into floats when the table has mixed column types (3183 became 3183.000).
    Here integers stay integers and only real floats get `digits` decimals.
    """
    if isinstance(table, pd.Series):
        table = table.to_frame()
    if index:
        table = table.reset_index(names=table.index.name or "")

    def fmt(value):
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    header = "| " + " | ".join(str(c) for c in table.columns) + " |"
    divider = "|" + "|".join("---" for _ in table.columns) + "|"
    lines = [header, divider]
    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)