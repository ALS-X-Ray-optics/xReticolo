"""Build examples/example_03_harmonics.xlsx: example 03 (first order and harmonics of a
VLS blazed grating) from 50 to 1600 eV.

The workbook has a "Live" sheet, whose cells fetch values from the xreticolo
server with WEBSERVICE (xreticolo-serve; Excel for Windows, LibreOffice Calc),
and a "Computed values" sheet with the same results as numbers, computed here.

    python examples/tools/make_example_03_workbook.py [output.xlsx]

Needs openpyxl (pip install openpyxl) and Octave. Check the result with
check_workbook.py.
"""
import datetime
import sys
import time
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

import xreticolo as xr

OUT = (sys.argv[1] if len(sys.argv) > 1
       else Path(__file__).resolve().parents[1] / "example_03_harmonics.xlsx")

# example 03 parameters (SSRL BL10-1 low-energy grating design, gold)
g_lpm, blaze_deg, cff, material = 850e3, 1.2, 2.1, "Au"
E0_eV, p_m, q_m = 100.0, 18.0, 23.5
E_start, E_step, E_stop = 50.0, 25.0, 1600.0
Es = np.arange(E_start, E_stop + E_step / 2, E_step)
N = len(Es)

# static values, computed now with xreticolo (same calculation as the notebook)
t0 = time.time()
eta = {m: [] for m in (1, 2, 3)}
for E in Es:
    alpha, _, _ = xr.vls_trajectory(E, E0_eV, g_lpm, p_m, q_m, cff)
    for m in (1, 2, 3):
        eta[m].append(float(xr.efficiency_blazedx(g_lpm, blaze_deg, m * E, np.pi / 2 - alpha,
                                                  material, m)))
print(f"computed {3 * N} efficiencies in {time.time() - t0:.0f} s")

ARIAL = "Arial"
f_body = Font(name=ARIAL, size=10)
f_bold = Font(name=ARIAL, size=10, bold=True)
f_title = Font(name=ARIAL, size=14, bold=True)
f_note = Font(name=ARIAL, size=9, italic=True, color="555555")
f_input = Font(name=ARIAL, size=10, color="0000FF")
fill_input = PatternFill("solid", start_color="FFFF00")
fill_head = PatternFill("solid", start_color="D9E1F2")
thin = Side(style="thin", color="999999")
box = Border(bottom=thin)

wb = Workbook()


def set_widths(ws, widths):
    for col, w in widths.items():
        ws.column_dimensions[col].width = w


def header_row(ws, row, labels):
    for j, text in enumerate(labels, start=1):
        c = ws.cell(row=row, column=j, value=text)
        c.font, c.fill, c.border = f_bold, fill_head, box
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.row_dimensions[row].height = 28


HEADERS = ["Fundamental E (eV)", "Order 1 at E", "Order 2 at 2E", "Order 3 at 3E",
           "Order 2 / order 1", "Order 3 / order 1"]

# ---------------------------------------------------------------- Live sheet
ws = wb.active
ws.title = "Live"
ws["A1"] = "Blazed grating: first order and harmonics (example 03), live from xreticolo"
ws["A1"].font = f_title
notes = [
    "Follows a VLS grating along its trajectory and gives the efficiency of the +1 order at E, "
    "the +2 order at 2E and the +3 order at 3E, at the same grating angle.",
    "Each value is fetched from the xreticolo server with WEBSERVICE. Start it first: "
    "run  xreticolo-serve  in a terminal (pip install xreticolo, GNU Octave required).",
    "WEBSERVICE exists in Excel for Windows and LibreOffice Calc only; elsewhere, use the "
    "'Computed values' sheet. A #VALUE! cell: open its URL in a browser to see why.",
    "Edit the yellow cells (blue text); everything else is a formula.",
]
for i, text in enumerate(notes, start=2):
    ws.cell(row=i, column=1, value=text).font = f_note

inputs = [  # (label, value, unit / note)
    ("Server URL", "http://127.0.0.1:8765", "xreticolo-serve default"),
    ("Line density", g_lpm, "lines/m (850 l/mm)"),
    ("Blaze angle", blaze_deg, "deg"),
    ("cff", cff, "fixed-focus constant at the design energy"),
    ("Material", material, "any formula, e.g. Pt, C, SiO2@2.2"),
    ("VLS design energy E0", E0_eV, "eV"),
    ("Source to grating p", p_m, "m"),
    ("Grating to focus q", q_m, "m"),
    ("First energy", E_start, "eV"),
    ("Energy step", E_step, "eV"),
]
first_input = 7
ws.cell(row=first_input - 1, column=1, value="Inputs").font = f_bold
for k, (label, value, unit) in enumerate(inputs):
    r = first_input + k
    ws.cell(row=r, column=1, value=label).font = f_body
    c = ws.cell(row=r, column=2, value=value)
    c.font, c.fill = f_input, fill_input
    ws.cell(row=r, column=3, value=unit).font = f_note
ws.cell(row=first_input + 1, column=2).number_format = "0"
ws.cell(row=first_input + 1, column=2).comment = Comment(
    "Grating parameters from the SSRL beamline 10-1 low-energy grating design, "
    "as in examples/example_03_harmonics.ipynb", "xreticolo")

(url, g, blaze, cff_c, mat, e0, p, q, e_first, e_step) = (f"$B${first_input + k}" for k in range(10))
prefix_row = first_input + len(inputs)
prefix = f"$B${prefix_row}"
ws.cell(row=prefix_row, column=1, value="Query (formula)").font = f_body
ws.cell(row=prefix_row, column=2, value=(
    f'=SUBSTITUTE({url}&"/blazed?g_lpm="&{g}&"&blaze_deg="&{blaze}&"&cff="&{cff_c}'
    f'&"&E0_eV="&{e0}&"&p_m="&{p}&"&q_m="&{q}&"&material="&{mat},",",".")'
)).font = f_body
ws.cell(row=prefix_row, column=3,
        value="shared part of every URL (commas become points for any locale)").font = f_note

head = prefix_row + 2
header_row(ws, head, HEADERS)
first, last = head + 1, head + N
for i in range(N):
    r = first + i
    ws.cell(row=r, column=1, value=f"={e_first}" if i == 0 else f"=A{r - 1}+{e_step}")
    for m in (1, 2, 3):
        energy = f"A{r}" if m == 1 else f"{m}*A{r}"
        ws.cell(row=r, column=1 + m, value=(
            f'=_xlfn.NUMBERVALUE(_xlfn.WEBSERVICE({prefix}&"&E_eV="'
            f'&SUBSTITUTE({energy},",",".")&"&order={m}"),".")'
        )).number_format = "0.0000"
    ws.cell(row=r, column=5, value=f"=C{r}/B{r}").number_format = "0.0%"
    ws.cell(row=r, column=6, value=f"=D{r}/B{r}").number_format = "0.0%"
    ws.cell(row=r, column=1).number_format = "0"
    for j in range(1, 7):
        ws.cell(row=r, column=j).font = f_body
set_widths(ws, {"A": 22, "B": 24, "C": 16, "D": 16, "E": 16, "F": 16})
ws.freeze_panes = f"A{first}"

# ---------------------------------------------------- Computed values sheet
wv = wb.create_sheet("Computed values")
wv["A1"] = "Blazed grating: first order and harmonics (example 03), computed values"
wv["A1"].font = f_title
vnotes = [
    f"Static results from xreticolo {xr.__version__}, computed {datetime.date.today()} with the default "
    "inputs of the 'Live' sheet: 850 l/mm, 1.2 deg blaze, Au, cff 2.1, VLS E0 = 100 eV, "
    "p = 18 m, q = 23.5 m.",
    "Columns B-D are numbers, not formulas: they do not change with the inputs. Ratios are formulas.",
    "Grating parameters: SSRL beamline 10-1 low-energy grating design "
    "(examples/example_03_harmonics.ipynb).",
]
for i, text in enumerate(vnotes, start=2):
    wv.cell(row=i, column=1, value=text).font = f_note
vhead = 6
header_row(wv, vhead, HEADERS)
v1, vN = vhead + 1, vhead + N
for i, E in enumerate(Es):
    r = v1 + i
    wv.cell(row=r, column=1, value=float(E)).number_format = "0"
    for m in (1, 2, 3):
        wv.cell(row=r, column=1 + m, value=eta[m][i]).number_format = "0.0000"
    wv.cell(row=r, column=5, value=f"=C{r}/B{r}").number_format = "0.0%"
    wv.cell(row=r, column=6, value=f"=D{r}/B{r}").number_format = "0.0%"
    for j in range(1, 7):
        wv.cell(row=r, column=j).font = f_body
set_widths(wv, {"A": 22, "B": 14, "C": 14, "D": 14, "E": 16, "F": 16})
wv.freeze_panes = f"A{v1}"

chart = ScatterChart()
chart.title = "850 l/mm, 1.2° blaze, Au, cff = 2.1"
chart.style = 13
chart.x_axis.title = "Fundamental photon energy E (eV)"
chart.y_axis.title = "Diffraction efficiency"
chart.x_axis.scaling.min, chart.x_axis.scaling.max = 0, 1600
chart.x_axis.majorUnit = 200
chart.y_axis.scaling.min = 0
chart.x_axis.number_format = "0"
chart.y_axis.number_format = "0.00"
x = Reference(wv, min_col=1, min_row=v1, max_row=vN)
for m, color in zip((1, 2, 3), ("2F6EBA", "D9822B", "3C9D5D")):
    ys = Reference(wv, min_col=1 + m, min_row=vhead, max_row=vN)
    s = Series(ys, x, title_from_data=True)
    s.marker.symbol = "none"
    s.smooth = False
    s.graphicalProperties.line.solidFill = color
    s.graphicalProperties.line.width = 22000
    chart.series.append(s)
chart.roundedCorners = False
chart.legend.position = "b"
chart.legend.overlay = False
chart.title.overlay = False
chart.x_axis.title.overlay = False
chart.y_axis.title.overlay = False
chart.x_axis.delete = False
chart.y_axis.delete = False
chart.width, chart.height = 18, 10
wv.add_chart(chart, "H6")

wb.save(OUT)
print("saved", OUT, "rows", N)
