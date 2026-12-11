"""Check an example workbook: evaluate its "Live" sheet against a running server.

Computes every formula of the "Live" sheet the way a spreadsheet does (text
concatenation with 15 significant digits, SUBSTITUTE, NUMBERVALUE,
WEBSERVICE), fetching each URL from the xreticolo server, and compares the
table with the "Computed values" sheet. Needs no spreadsheet program.

    xreticolo-serve --port 8799 &            # a server running this code
    python examples/tools/check_workbook.py examples/example_05_monochromator_throughput.xlsx \\
        --server http://127.0.0.1:8799

Exits with status 1 if a cell differs by more than --rtol.

Only the formula subset the generators write is understood; this is a test
tool, not a spreadsheet engine. Workbook formulas are evaluated with eval():
run it only on workbooks you generated.
"""

import argparse
import functools
import re
import sys
import urllib.request

from openpyxl import load_workbook

_CELL = re.compile(r"\b([A-Z]{1,2}[0-9]+)\b")
_STRING = re.compile(r'("[^"]*")')


def _text(value):
    """A value as a spreadsheet turns it into text: 15 significant digits."""
    if isinstance(value, str):
        return value
    return format(float(value), ".15g")


class _Text:
    """A string operand; `|` stands for the spreadsheet's `&`."""

    def __init__(self, value):
        self.value = value

    def __or__(self, other):
        return _Text(_text(_unwrap(self)) + _text(_unwrap(other)))

    def __ror__(self, other):
        return _Text(_text(_unwrap(other)) + _text(_unwrap(self)))


def _unwrap(x):
    return x.value if isinstance(x, _Text) else x


class Evaluator:
    def __init__(self, workbook, server_from, server_to, timeout_s=120):
        self.wb = workbook
        self.server_from, self.server_to = server_from, server_to
        self.timeout_s = timeout_s
        self.calls = 0
        self.value = functools.lru_cache(maxsize=None)(self._value)

    def _webservice(self, url):
        self.calls += 1
        url = _unwrap(url).replace(self.server_from, self.server_to, 1)
        with urllib.request.urlopen(url, timeout=self.timeout_s) as response:
            return response.read().decode()

    def _value(self, sheet, ref):
        v = self.wb[sheet][ref].value
        if not (isinstance(v, str) and v.startswith("=")):
            return v
        expr = v[1:].replace("_xlfn.", "").replace("$", "")
        parts = _STRING.split(expr)                         # odd indices: "literals"
        for i in range(0, len(parts), 2):
            parts[i] = _CELL.sub(lambda m: f'V("{sheet}", "{m.group(1)}")', parts[i])
            parts[i] = parts[i].replace("&", "|")
        for i in range(1, len(parts), 2):
            parts[i] = f"_Text({parts[i]})"
        names = {
            "V": self.value,
            "_Text": _Text,
            "WEBSERVICE": self._webservice,
            "NUMBERVALUE": lambda s, sep: float(_unwrap(s)),
            "SUBSTITUTE": lambda x, a, b: _text(_unwrap(x)).replace(_unwrap(a), _unwrap(b)),
        }
        return _unwrap(eval("".join(parts), {"__builtins__": {}}, names))


def _table(ws):
    """(first data row, number of rows, number of columns) of the sheet's table."""
    header = next(r for r in range(1, ws.max_row + 1)
                  if str(ws.cell(r, 1).value or "").endswith("E (eV)"))
    n_cols = 0
    while ws.cell(header, n_cols + 1).value:
        n_cols += 1
    n_rows = 0
    while ws.cell(header + 1 + n_rows, 1).value is not None:
        n_rows += 1
    return header + 1, n_rows, n_cols


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("workbook")
    parser.add_argument("--server", default="http://127.0.0.1:8765",
                        help="server to query (default http://127.0.0.1:8765)")
    parser.add_argument("--rtol", type=float, default=1e-9)
    args = parser.parse_args(argv)

    wb = load_workbook(args.workbook)
    live, static = wb["Live"], wb["Computed values"]
    server_from = live["B7"].value                      # the "Server URL" input
    evaluator = Evaluator(wb, server_from, args.server.rstrip("/"))

    live_first, n_rows, n_cols = _table(live)
    static_first, n_static, n_cols_static = _table(static)
    if (n_rows, n_cols) != (n_static, n_cols_static):
        sys.exit(f"tables differ in size: Live {n_rows}x{n_cols}, "
                 f"Computed values {n_static}x{n_cols_static}")

    worst, where = 0.0, None
    for i in range(n_rows):
        for c in range(1, n_cols + 1):
            col = chr(64 + c)
            a = evaluator.value("Live", f"{col}{live_first + i}")
            b = evaluator.value("Computed values", f"{col}{static_first + i}")
            diff = abs(a - b) / max(abs(b), 1e-300)
            if diff > worst:
                worst, where = diff, f"{col}{live_first + i}"
    print(f"{args.workbook}: {n_rows} rows x {n_cols} columns, {evaluator.calls} server "
          f"requests, largest relative difference {worst:.2e}"
          + (f" (Live!{where})" if where else ""))
    return 0 if worst <= args.rtol else 1


if __name__ == "__main__":
    sys.exit(main())
