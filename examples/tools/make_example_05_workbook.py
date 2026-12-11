"""Build examples/example_05_monochromator_throughput.xlsx: example 05 (pre-mirror and
VLS blazed grating, with harmonics) from 250 to 4000 eV.

The workbook has a "Live" sheet, whose cells fetch values from the xreticolo
server with WEBSERVICE (xreticolo-serve; Excel for Windows, LibreOffice Calc),
and a "Computed values" sheet with the same results as numbers, computed here.

    python examples/tools/make_example_05_workbook.py [output.xlsx]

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
       else Path(__file__).resolve().parents[1] / "example_05_monochromator_throughput.xlsx")

# example 05 parameters: the VLS blazed grating of example 01 and a gold pre-mirror
g_lpm, blaze_deg, cff, grating_material = 287.44e3, 0.40, 1.577, "Au"
E0_eV, p_m, q_m = 806.0, 24.301, 7.573
mirror_material = "Au"
E_start, E_step, E_stop = 250.0, 25.0, 4000.0
Es = np.arange(E_start, E_stop + E_step / 2, E_step)
N = len(Es)

t0 = time.time()
alpha, beta, theta = xr.vls_trajectory(Es, E0_eV, g_lpm, p_m, q_m, cff)
mirror_deg = np.degrees(np.pi / 2 - theta)
grating_deg = np.degrees(np.pi / 2 - alpha)
R = {m: xr.mirror_reflectivity(mirror_material, m * Es, np.pi / 2 - theta) for m in (1, 2, 3)}
eta = {m: np.array([float(xr.efficiency_blazedx(g_lpm, blaze_deg, m * E, np.pi / 2 - a,
                                                grating_material, m))
                    for E, a in zip(Es, alpha)]) for m in (1, 2, 3)}
print(f"computed in {time.time() - t0:.0f} s")

ARIAL = "Arial"
f_body = Font(name=ARIAL, size=10)
f_bold = Font(name=ARIAL, size=10, bold=True)
f_title = Font(name=ARIAL, size=14, bold=True)
f_note = Font(name=ARIAL, size=9, italic=True, color="555555")
f_input = Font(name=ARIAL, size=10, color="0000FF")
fill_input = PatternFill("solid", start_color="FFFF00")
fill_head = PatternFill("solid", start_color="D9E1F2")
box = Border(bottom=Side(style="thin", color="999999"))

HEADERS = [
    "Photon energy E (eV)",
    "Pre-mirror grazing angle (deg)",
    "Grating grazing angle (deg)",
    "Mirror reflectivity at E",
    "Mirror reflectivity at 2E",
    "Mirror reflectivity at 3E",
    "Grating order 1 at E",
    "Grating order 2 at 2E",
    "Grating order 3 at 3E",
    "Throughput order 1 at E (mirror x grating)",
    "Throughput order 2 at 2E",
    "Throughput order 3 at 3E",
    "Contamination 2E / E",
    "Contamination 3E / E",
]
FORMATS = ["0", "0.0000", "0.0000"] + ["0.0000"] * 9 + ["0.00%", "0.00%"]
WIDTHS = [14, 14, 13, 13, 13, 13, 12, 12, 12, 17, 13, 13, 14, 14]


def header_row(ws, row):
    for j, text in enumerate(HEADERS, start=1):
        c = ws.cell(row=row, column=j, value=text)
        c.font, c.fill, c.border = f_bold, fill_head, box
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 54


def derived(ws, r):
    """Throughputs and contamination: formulas on both sheets."""
    ws.cell(row=r, column=10, value=f"=D{r}*G{r}")
    ws.cell(row=r, column=11, value=f"=E{r}*H{r}")
    ws.cell(row=r, column=12, value=f"=F{r}*I{r}")
    ws.cell(row=r, column=13, value=f"=K{r}/J{r}")
    ws.cell(row=r, column=14, value=f"=L{r}/J{r}")


def style_row(ws, r):
    for j, fmt in enumerate(FORMATS, start=1):
        c = ws.cell(row=r, column=j)
        c.number_format, c.font = fmt, f_body


def set_widths(ws, first_col_width):
    for j, w in enumerate(WIDTHS, start=1):
        ws.column_dimensions[chr(64 + j)].width = w
    ws.column_dimensions["A"].width = first_col_width


wb = Workbook()

# ---------------------------------------------------------------- Live sheet
ws = wb.active
ws.title = "Live"
ws["A1"] = "Monochromator throughput: pre-mirror and grating (example 05), live from xreticolo"
ws["A1"].font = f_title
notes = [
    "A PGM: plane pre-mirror at grazing angle 90 deg - theta (theta = half included angle on the "
    "grating), then a VLS blazed grating along its trajectory. Throughput = mirror reflectivity "
    "x grating efficiency.",
    "Harmonics: at the same angles, order m passes energy mE. Their throughput includes the "
    "mirror's reflectivity at mE, so contamination = throughput(mE, order m) / throughput(E, order 1).",
    "Each value comes from the xreticolo server with WEBSERVICE: run  xreticolo-serve  first. "
    "Excel for Windows or LibreOffice Calc only (LibreOffice: click 'Allow updating').",
    "Edit the yellow cells (blue text); everything else is a formula. Mirror reflectivity is for "
    "s-polarization, as in example 05.",
]
for i, text in enumerate(notes, start=2):
    ws.cell(row=i, column=1, value=text).font = f_note

inputs = [
    ("Server URL", "http://127.0.0.1:8765", "xreticolo-serve default"),
    ("Line density", g_lpm, "lines/m (287.44 l/mm)"),
    ("Blaze angle", blaze_deg, "deg"),
    ("cff", cff, "fixed-focus constant at the design energy"),
    ("Grating coating", grating_material, "any formula, e.g. Pt, Ni, SiO2@2.2"),
    ("VLS design energy E0", E0_eV, "eV"),
    ("Source to grating p", p_m, "m"),
    ("Grating to focus q", q_m, "m"),
    ("Pre-mirror coating", mirror_material, "e.g. Au, Rh, Ni, C"),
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
    "Grating and pre-mirror of examples/example_05_monochromator_throughput.ipynb "
    "(the VLS blazed grating of example 01)", "xreticolo")
(url, g, blaze, cff_c, gmat, e0, p, q, mmat, e_first, e_step) = (
    f"$B${first_input + k}" for k in range(len(inputs)))

pre = first_input + len(inputs)
vls = f'"&cff="&{cff_c}&"&E0_eV="&{e0}&"&p_m="&{p}&"&q_m="&{q}'
prefixes = [
    ("Grating query", f'=SUBSTITUTE({url}&"/blazed?g_lpm="&{g}&"&blaze_deg="&{blaze}&{vls}'
                      f'&"&material="&{gmat},",",".")'),
    ("Angle query", f'=SUBSTITUTE({url}&"/angles?g_lpm="&{g}&{vls},",",".")'),
    ("Mirror query", f'=SUBSTITUTE({url}&"/mirror?material="&{mmat},",",".")'),
]
for k, (label, formula) in enumerate(prefixes):
    ws.cell(row=pre + k, column=1, value=label + " (formula)").font = f_body
    ws.cell(row=pre + k, column=2, value=formula).font = f_body
ws.cell(row=pre, column=3, value="shared parts of the URLs (commas become points for any locale)").font = f_note
q_grating, q_angle, q_mirror = (f"$B${pre + k}" for k in range(3))


def ws_call(query, rest):
    return f'=_xlfn.NUMBERVALUE(_xlfn.WEBSERVICE({query}&{rest}),".")'


def num(expr):
    return f'SUBSTITUTE({expr},",",".")'


head = pre + len(prefixes) + 1
header_row(ws, head)
first = head + 1
for i in range(N):
    r = first + i
    ws.cell(row=r, column=1, value=f"={e_first}" if i == 0 else f"=A{r - 1}+{e_step}")
    ws.cell(row=r, column=2, value=ws_call(q_angle, f'"&which=premirror&E_eV="&{num(f"A{r}")}'))
    ws.cell(row=r, column=3, value=ws_call(q_angle, f'"&which=grating&E_eV="&{num(f"A{r}")}'))
    for m, col in zip((1, 2, 3), (4, 5, 6)):
        energy = f"A{r}" if m == 1 else f"{m}*A{r}"
        ws.cell(row=r, column=col, value=ws_call(
            q_mirror, f'"&E_eV="&{num(energy)}&"&grazing_deg="&{num(f"B{r}")}'))
    for m, col in zip((1, 2, 3), (7, 8, 9)):
        energy = f"A{r}" if m == 1 else f"{m}*A{r}"
        ws.cell(row=r, column=col, value=ws_call(
            q_grating, f'"&E_eV="&{num(energy)}&"&order={m}"'))
    derived(ws, r)
    style_row(ws, r)
set_widths(ws, 22)
ws.column_dimensions["B"].width = 26
ws.freeze_panes = f"B{first}"

# ---------------------------------------------------- Computed values sheet
wv = wb.create_sheet("Computed values")
wv["A1"] = "Monochromator throughput: pre-mirror and grating (example 05), computed values"
wv["A1"].font = f_title
vnotes = [
    f"Static results from xreticolo {xr.__version__}, computed {datetime.date.today()} with the default inputs "
    "of the 'Live' sheet: 287.44 l/mm, 0.40 deg blaze, Au grating, cff 1.577, VLS E0 = 806 eV, "
    "p = 24.301 m, q = 7.573 m, Au pre-mirror (s-polarization).",
    "Columns B-I are numbers, not formulas: they do not change with the inputs. Columns J-N are "
    "formulas. Charts on the right.",
    "Parameters from examples/example_05_monochromator_throughput.ipynb.",
]
for i, text in enumerate(vnotes, start=2):
    wv.cell(row=i, column=1, value=text).font = f_note
vhead = 6
header_row(wv, vhead)
v1, vN = vhead + 1, vhead + N
for i in range(N):
    r = v1 + i
    values = [float(Es[i]), mirror_deg[i], grating_deg[i], R[1][i], R[2][i], R[3][i],
              eta[1][i], eta[2][i], eta[3][i]]
    for j, v in enumerate(values, start=1):
        wv.cell(row=r, column=j, value=float(v))
    derived(wv, r)
    style_row(wv, r)
set_widths(wv, 14)
wv.freeze_panes = f"B{v1}"


def scatter(title, ytitle, cols, colors, log=False):
    chart = ScatterChart()
    chart.title = title
    chart.style = 13
    chart.x_axis.title = "Photon energy E (eV)"
    chart.y_axis.title = ytitle
    chart.x_axis.scaling.min, chart.x_axis.scaling.max = 0, 4000
    chart.x_axis.majorUnit = 500
    chart.x_axis.number_format = "0"
    if log:
        chart.y_axis.scaling.logBase = 10
        chart.y_axis.number_format = "0.0E+0"
    else:
        chart.y_axis.scaling.min, chart.y_axis.scaling.max = 0, 1
        chart.y_axis.number_format = "0.0"
    x = Reference(wv, min_col=1, min_row=v1, max_row=vN)
    for col, color in zip(cols, colors):
        s = Series(Reference(wv, min_col=col, min_row=vhead, max_row=vN), x, title_from_data=True)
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
    return chart


wv.add_chart(scatter("Pre-mirror x grating (Au, Au)", "Reflectivity / efficiency",
                     (4, 7, 10), ("D9822B", "2F6EBA", "222222")), "P6")
wv.add_chart(scatter("Harmonic contamination", "Throughput ratio (log scale)",
                     (13, 14), ("D9822B", "3C9D5D"), log=True), "P27")

wb.save(OUT)
print("saved", OUT, "rows", N, "first data row Live", first, "Computed", v1)
