#!/usr/bin/env python3
"""Build the plain midterm Word report, checking numbers against the notebook."""
from pathlib import Path
from html.parser import HTMLParser
import ast
import hashlib
import json
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "output/docx/IS755_Midterm_Progress_Report.docx"
TITLE = "Vehicle Position Estimation and Path Prediction with Missing Data"
METRICS = ["gap_mean_error", "gap_end_error", "ade_top1", "fde_top1", "minade6", "minfde6"]

class HTMLRows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell = [], None, None
    def handle_starttag(self, tag, attrs):
        if tag == "tr": self.row = []
        elif tag in ("td", "th"): self.cell = []
    def handle_data(self, data):
        if self.cell is not None: self.cell.append(data)
    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None

def verify_numbers():
    notebook_path = ROOT / "notebooks/IS755_Project.ipynb"
    notebook = json.loads(notebook_path.read_text())
    result_dir = ROOT / "artifacts/womd_pilot"
    summary = json.loads((result_dir / "summary.json").read_text())
    config = json.loads((result_dir / "config.json").read_text())
    manifest = json.loads((ROOT / "data/processed/womd_pilot.manifest.json").read_text())
    predictions = pd.read_csv(result_dir / "predictions.csv")
    def displayed_rows(index):
        output = next(o["data"]["text/html"] for o in notebook["cells"][index]["outputs"] if "text/html" in o.get("data", {}))
        parser = HTMLRows()
        parser.feed("".join(output))
        return parser.rows
    counts = {}
    npz = ROOT / "data/processed/womd_pilot.npz"
    with npz.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == config["data_sha256"]
    with np.load(npz) as arrays:
        for split in ("train", "val", "test"):
            selected = arrays["split"] == split
            counts[split] = [len(np.unique(arrays["group_ids"][selected])),
                len(set(zip(arrays["scenario_ids"][selected], arrays["target_ids"][selected]))), int(selected.sum())]
            assert counts[split] == [manifest["contributing_source_records_by_split"][split],
                manifest["selected_targets_by_split"][split], manifest["examples_by_split"][split]]
        assert len(arrays["split"]) == manifest["examples"] == 2252
        assert np.all(arrays["target_valid"].sum(axis=1) == 21)
        assert set(arrays["gap_steps"]) == {0, 5, 10, 20}
        for split, other in [("train", "val"), ("train", "test"), ("val", "test")]:
            assert set(arrays["group_ids"][arrays["split"] == split]).isdisjoint(set(arrays["group_ids"][arrays["split"] == other]))
        test_ids = set(zip(arrays["scenario_ids"][arrays["split"] == "test"].astype(str),
            arrays["target_ids"][arrays["split"] == "test"].astype(str)))
    for row in displayed_rows(5)[1:]:
        assert [int(v) for v in row[2:]] == counts[row[1]]
    assert sum(v[1] for v in counts.values()) == manifest["selected_targets"] == 563
    assert {tuple(map(str, row)) for row in predictions[["scenario_id", "target_id"]].drop_duplicates().to_numpy()} == test_ids
    at_one = predictions[predictions.gap_seconds == 1]
    measured = at_one.groupby(["model", "seed"])[METRICS].mean().groupby("model").agg(["mean", "std"])
    checked = 0
    for row in displayed_rows(11):
        if row and row[0] in measured.index:
            assert np.allclose([float(v) for v in row[1:]], measured.loc[row[0]].to_numpy().round(3), equal_nan=True, atol=1e-12)
            checked += len(row) - 1
    assert checked == 108
    for row in summary["by_gap"]:
        selected = predictions[(predictions.model == row["model"]) & (predictions.gap_seconds == row["gap_seconds"])]
        assert selected[["scenario_id", "target_id"]].drop_duplicates().shape[0] == 76
        assert selected.group_id.nunique() == 39
        for metric in METRICS:
            value = selected[metric].mean()
            if row[metric] is None: assert np.isnan(value)
            else: assert np.isclose(value, row[metric], atol=1e-12, rtol=1e-12)
    text = "".join(next(o["text"] for o in notebook["cells"][12]["outputs"] if "text" in o))
    assert json.JSONDecoder().raw_decode(text)[0] == summary["primary_paired_contrast"]
    training = pd.read_csv(result_dir / "training.csv")
    assert len(training[["model", "seed"]].drop_duplicates()) == len(summary["runs"]) == 21
    assert training.epoch.max() == config["epochs"] == 12
    assert set(config["seeds"]) == {0, 1, 2}
    assert config["batch_size"] == 64
    assert all((ROOT / run["checkpoint"]).exists() for run in summary["runs"])
    constants = {}
    for node in ast.parse((ROOT / "src/is755_motion/data.py").read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ["CUTOFF", "HISTORY", "FUTURE", "GAPS", "NEIGHBORS", "MAP_POINTS"]:
                    constants[target.id] = ast.literal_eval(node.value)
    assert constants == {"CUTOFF": 40, "HISTORY": 21, "FUTURE": 30, "GAPS": (0, 5, 10, 20), "NEIGHBORS": 8, "MAP_POINTS": 32}
    sources = pd.read_csv(ROOT / "data/processed/womd_pilot.sources.csv")
    assert len(sources) == manifest["source_records"] == 292
    assert sum(source["records"] for source in manifest["sources"]) == manifest["source_records_scanned"] == 293
    assert len(manifest["sources"]) == 4 and len(manifest["excluded_source_records"]) == 1
    audit = {"status": "PASS", "notebook": str(notebook_path), "notebook_metric_values_checked": checked,
        "saved_metric_values_recomputed": len(summary["by_gap"]) * len(METRICS), "counts": counts,
        "code_constants": constants, "neural_fits_verified": len(summary["runs"]),
        "note": "Saved notebook outputs and per-example errors were checked. No models were retrained."}
    return measured, audit

def main():
    measured, audit = verify_numbers()
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin = section.right_margin = Inches(.7)
    section.top_margin = section.bottom_margin = Inches(.6)
    section.footer_distance = Inches(.28)
    for name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "List Bullet", "Caption"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(11)
        style.paragraph_format.line_spacing = Pt(13.2)
        style.paragraph_format.space_after = Pt(5)
    doc.styles["Normal"].paragraph_format.widow_control = True
    title = doc.styles["Title"]
    title.font.size, title.font.bold = Pt(16), True
    title.paragraph_format.line_spacing = Pt(18)
    title.paragraph_format.space_after = Pt(7)
    for name, size in [("Heading 1", 12), ("Heading 2", 11)]:
        style = doc.styles[name]
        style.font.size, style.font.bold = Pt(size), True
        style.paragraph_format.space_before = Pt(7 if name == "Heading 1" else 4)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.keep_with_next = True
    for name in ("Title", "Subtitle", "Heading 1", "Heading 2"):
        for border in list(doc.styles[name].element.xpath("./w:pPr/w:pBdr")):
            border.getparent().remove(border)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = TITLE
    doc.core_properties.subject = "Midterm project progress report"
    doc.core_properties.author = "Team Vision - Vamsi and Sriman"
    markdown = []
    def p(text, style=None):
        result = doc.add_paragraph(text, style=style)
        markdown.extend([text, ""])
        return result
    def h(text, level=1, new_page=False):
        result = doc.add_heading(text, level=level)
        result.paragraph_format.page_break_before = new_page
        markdown.extend(["#" * (level + 1) + " " + text, ""])
    def bullet(text):
        result = p(text, "List Bullet")
        result.paragraph_format.space_after = Pt(2)
        markdown[-2] = "- " + text
    def table(headers, rows, widths):
        result = doc.add_table(rows=1, cols=len(headers))
        result.autofit = False
        for column, width in zip(result.columns, widths): column.width = Inches(width)
        for cell, text in zip(result.rows[0].cells, headers): cell.text = text
        repeat = OxmlElement("w:tblHeader")
        result.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row in rows:
            for cell, text in zip(result.add_row().cells, row): cell.text = str(text)
        for ri, row in enumerate(result.rows):
            prevent = OxmlElement("w:cantSplit")
            row._tr.get_or_add_trPr().append(prevent)
            for ci, cell in enumerate(row.cells):
                cell.width = Inches(widths[ci])
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                props = cell._tc.get_or_add_tcPr()
                borders = OxmlElement("w:tcBorders")
                for edge in ("top", "left", "bottom", "right"):
                    line = OxmlElement("w:" + edge)
                    for key, value in [("val", "single"), ("sz", "4"), ("color", "000000")]: line.set(qn("w:" + key), value)
                    borders.append(line)
                props.append(borders)
                margins = OxmlElement("w:tcMar")
                for edge, value in [("top", "65"), ("bottom", "65"), ("left", "90"), ("right", "90")]:
                    item = OxmlElement("w:" + edge)
                    item.set(qn("w:w"), value)
                    item.set(qn("w:type"), "dxa")
                    margins.append(item)
                props.append(margins)
                for para in cell.paragraphs:
                    para.paragraph_format.space_after = Pt(0)
                    para.paragraph_format.line_spacing = Pt(12)
                    para.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    for run in para.runs:
                        run.font.name = "Times New Roman"
                        run.font.size = Pt(10.5)
                        run.font.bold = ri == 0
                        run.font.color.rgb = RGBColor(0, 0, 0)
        markdown.extend(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
        markdown.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        markdown.append("")

    p(TITLE, "Title")
    p("Midterm Project Progress Report\nIS 755 Advanced Artificial Intelligence\nTeam Vision\nVamsi and Sriman")
    h("1 Significance of the topic")
    p("A vehicle can disappear from a tracking system for a short time. It may slow down or turn during that gap. Using only its last speed can give the wrong position. Nearby traffic and road lanes may help. Our project tests whether these clues improve the position estimate and the predicted path.")
    h("2 Problem and background")
    p("The project starts with a vehicle whose earlier movements are known. The model gets about two seconds of its past motion. It must estimate the missing positions and predict the path for the next three seconds after a fixed cutoff. The tests use gaps of 0, 0.5, 1, and 2 seconds.")
    p("The data come from the Waymo Open Motion Dataset [1]. Part of a known path is hidden on purpose. The true positions are kept to check the answers. Nearby road users can provide new information during the gap. The model can use only information available at each step. It cannot use later data to predict an earlier position. The gaps are created for the test, so they do not prove that a sensor lost sight of a vehicle.")
    h("3 Related work")
    p("Social Attention [2] learns how much nearby pedestrians matter when predicting motion. It gives us a reason to compare learned weights with distance weights. Scene Informer [3] uses attention to study hidden road users and predict paths. Wayformer [4] uses attention to combine motion and road information. These papers guide the project. Our code uses smaller models, and the target vehicle is already known.")
    h("4 Overall goals")
    bullet("Build a working data preparation and testing process.")
    bullet("Estimate vehicle positions during short gaps and predict the next path.")
    bullet("Test whether nearby traffic helps and compare ways to use it.")
    bullet("Use more data and compare more models for the final project.")

    h("5 Progress so far", new_page=True)
    p("The code can load the data, create gaps, train models, and save test errors. Small example files and made-up scenes were used to check the code first. The early results below use real Waymo data. This midterm report focuses on simple motion models and the first GRU tests.")
    h("6 Implementation details")
    h("Data collection and preparation", 2)
    p("The pilot uses four Waymo training files obtained through authorized access. Of 293 records checked, 292 were read successfully. One record had inconsistent time and track lengths and was left out. Up to two vehicles with complete motion data were selected per record. This gave 563 vehicles. Four gap settings per vehicle produced 2,252 examples.")
    p("There are 413 vehicles for training, 74 for validation, and 76 for testing. These give 1,652, 296, and 304 examples. All versions from one source record stay in the same group. Validation data help choose the saved model. Test data measure its errors.")
    p("Each example keeps 21 recorded time steps over about two seconds. Hidden values are set to zero and marked as missing. Positions are measured from the vehicle's last known position and direction. The inputs include up to eight nearby road users within 50 meters and 32 road lane points. The code checks which nearby observations are available at each step.")
    h("Methods and training", 2)
    p("Constant velocity continues the last speed and direction. Constant acceleration uses the recent change in motion. The learned models use a gated recurrent unit, or GRU, to keep information from earlier steps. Three versions give nearby road users equal weights, distance weights, or learned weights. A weight controls how much a road user's information is used.")
    p("Each of these three GRU versions was trained three times with different random starting values. Each run used batches of 64 examples and up to 12 passes through the training data. Validation results were used to choose the saved model.")
    h("7 Early results")
    p("The table shows results for a one second gap. The first error is measured at the end of the gap. The second is the average error over the next three seconds. All values are in meters. Lower values are better.")
    labels = [("cv", "Constant velocity"), ("ca", "Constant acceleration"), ("equal_gru", "GRU with equal weights"), ("distance_gru", "GRU with distance weights"), ("learned_gru", "GRU with learned weights")]
    results = [[label, f"{measured.loc[name, ('gap_end_error', 'mean')]:.3f}", f"{measured.loc[name, ('ade_top1', 'mean')]:.3f}"] for name, label in labels]
    table(["Method", "Error after gap", "Average future error"], results, [3.1, 1.8, 2.2])
    note = p("Test set: 76 vehicles from 39 source records. GRU results average three runs. Each GRU produces six paths; the table uses its highest scored path.")
    note.paragraph_format.space_before = Pt(4)
    for run in note.runs: run.font.size = Pt(10)

    h("8 Ongoing work and issues", new_page=True)
    p("The learned weights did not beat the distance weights in these tests. Constant velocity has lower error than the GRU versions on this small test set. Many vehicles move slowly or stay stopped, which can favor a simple method. The sample and training runs are limited, so these results are not a final conclusion.")
    p("The final stage will use more source records and examine moving vehicles, turns, and braking. It will include a wider comparison with attention models. It will also test larger input limits and check what changes when nearby traffic or road information is removed. Detailed statistics and error examples will be part of the final report.")
    h("9 Timeline")
    p("November 10 to 22: Expand the data and review the wider model tests. Check that data from related records stay together.")
    p("November 23 to 30: Study errors and compare results for different types of motion. Test changes to the nearby traffic and road inputs.")
    p("December 1 to 7: Prepare slides and practice the final presentation.")
    p("December 8 to 14: Finish the report, check the saved files, and prepare the final package. The syllabus lists December 7 for the presentation and December 14 for the report. These dates are tentative.")
    h("10 Final deliverables")
    p("The final package will include the Python code, a runnable notebook, trained model files, result tables, and example plots. It will include data preparation steps, the data split list, the final report, and presentation slides. Raw registered data and account details will not be shared.")
    h("11 Team roles")
    p("In the proposal, Sriman is assigned data preparation, basic models, and evaluation. Vamsi is assigned model design, use of nearby traffic, and training. Both team members share the analysis, report, and presentation work.")
    h("References")
    references = [
        "[1] S. Ettinger et al. Large Scale Interactive Motion Forecasting for Autonomous Driving: The Waymo Open Motion Dataset. ICCV, 2021. https://arxiv.org/abs/2104.10133",
        "[2] A. Vemula, K. Muelling, and J. Oh. Social Attention: Modeling Attention in Human Crowds. ICRA, 2018. https://arxiv.org/abs/1710.04689",
        "[3] B. Lange, J. Li, and M. J. Kochenderfer. Scene Informer: Anchor-based Occlusion Inference and Trajectory Prediction in Partially Observable Environments. ICRA, 2024. https://arxiv.org/abs/2309.13893",
        "[4] N. Nayakanti et al. Wayformer: Motion Forecasting via Simple & Efficient Attention Networks. 2022. https://arxiv.org/abs/2207.05844",
    ]
    for text in references:
        ref = p(text)
        ref.paragraph_format.line_spacing = Pt(11)
        ref.paragraph_format.space_after = Pt(4)
        for run in ref.runs: run.font.size = Pt(9)
    DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(DOCX)
    (ROOT / "docs/midterm_report.md").write_text("\n".join(markdown) + "\n")
    verification = ROOT / "tmp/pdfs/midterm_numbers_verification.json"
    verification.parent.mkdir(parents=True, exist_ok=True)
    verification.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"word": str(DOCX), "numbers_verified": audit["status"], "midterm_methods_reported": len(labels)}, indent=2))

if __name__ == "__main__":
    main()
