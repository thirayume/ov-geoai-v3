"""
OV-GeoAI-v3 Standardized Excel Field-Survey & Weather Template Generator
========================================================================
Creates 4 formatted `.xlsx` templates in `OV-GeoAI-v3/templates/`:
  1. Template_01_Snail_Field_Survey.xlsx
  2. Template_02_Fish_Metacercariae_Survey.xlsx
  3. Template_03_Human_OV_Surveillance.xlsx
  4. Template_04_TMD_Weather_Station.xlsx

Each workbook contains:
  - Sheet 1 (`Survey_Data`): Styled headers + 3 realistic example rows ready to replace.
  - Sheet 2 (`Data_Dictionary`): Column name, required flag, data type, units/allowed range, description.

CLI:
  python -m src.data.templates
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

_PROJ_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from src.utils.config import get_project_root  # noqa: E402

TEMPLATE_SPECS: dict[str, dict[str, Any]] = {
    "snail": {
        "filename": "Template_01_Snail_Field_Survey.xlsx",
        "title": "Bithynia Snail Field Survey & Water Chemistry (Bs.g., B.f., Bs.s.)",
        "header_color": "0F766E",
        "columns": [
            ("site_id", "Yes", "Text", "e.g., KKN-2026-01", "Unique sampling site identifier"),
            ("survey_date", "Yes", "Date", "YYYY-MM-DD", "Field collection date"),
            ("province", "Yes", "Text", "Thai or English", "Province name (e.g., Khon Kaen or ขอนแก่น)"),
            ("district", "Yes", "Text", "Thai or English", "District / Amphoe name"),
            ("tambon", "Yes", "Text", "Thai or English", "Sub-district / Tambon name"),
            ("lat", "Yes", "Float", "5.5 to 20.6", "WGS84 Latitude (decimal degrees)"),
            ("lon", "Yes", "Float", "97.2 to 105.7", "WGS84 Longitude (decimal degrees)"),
            ("water_temp_c", "No", "Float", "10.0 to 42.0 °C", "Water temperature at collection site"),
            ("water_ph", "No", "Float", "4.0 to 10.5", "Water pH"),
            ("salinity_ppt", "No", "Float", "0.0 to 10.0 ppt", "Water salinity (parts per thousand)"),
            ("do_mg_l", "No", "Float", "0.0 to 16.0 mg/L", "Dissolved oxygen (mg/L)"),
            ("conductivity_ms_cm", "No", "Float", ">= 0 mS/cm", "Electrical conductivity"),
            ("Bsg_count", "Yes", "Integer", ">= 0", "Bithynia siamensis goniomphalos collected count"),
            ("Bf_count", "Yes", "Integer", ">= 0", "Bithynia funiculata collected count"),
            ("Bss_count", "Yes", "Integer", ">= 0", "Bithynia siamensis siamensis collected count"),
            ("snail_tested", "Yes", "Integer", ">= 0", "Total Bithynia snails examined for cercarial shedding"),
            ("ov_cercariae_positive", "Yes", "Integer", "0 .. snail_tested", "Number of snails shedding confirmed OV cercariae"),
            ("notes", "No", "Text", "Free text", "Habitat type (paddy, canal, weir, pond) / remarks"),
        ],
        "examples": [
            ["KKN-2026-001", "2026-11-15", "Khon Kaen", "Mueang Khon Kaen", "Nai Mueang", 16.4322, 102.8236, 27.4, 7.6, 0.14, 5.4, 0.28, 185, 0, 0, 185, 4, "Paddy irrigation canal near Chi basin"],
            ["CMI-2026-002", "2026-11-18", "Chiang Mai", "San Pa Tong", "Yu Wa", 18.6251, 98.8942, 24.8, 7.2, 0.05, 6.2, 0.12, 0, 142, 0, 142, 2, "Cool slow-flowing highland stream"],
            ["AYA-2026-003", "2026-11-20", "Phra Nakhon Si Ayutthaya", "Bang Sai", "Bang Sai", 14.2104, 100.4981, 28.9, 7.1, 0.19, 4.8, 0.34, 0, 0, 96, 96, 0, "Central lowland wetland canal"],
        ],
    },
    "fish": {
        "filename": "Template_02_Fish_Metacercariae_Survey.xlsx",
        "title": "Cyprinid Fish Metacercariae Surveillance",
        "header_color": "0369A1",
        "columns": [
            ("site_id", "Yes", "Text", "e.g., FISH-2026-01", "Unique fish sampling site/market ID"),
            ("survey_date", "Yes", "Date", "YYYY-MM-DD", "Sampling date"),
            ("province", "Yes", "Text", "Thai or English", "Province name"),
            ("district", "Yes", "Text", "Thai or English", "District / Amphoe name"),
            ("tambon", "Yes", "Text", "Thai or English", "Sub-district / Tambon name"),
            ("lat", "Yes", "Float", "5.5 to 20.6", "WGS84 Latitude"),
            ("lon", "Yes", "Float", "97.2 to 105.7", "WGS84 Longitude"),
            ("waterbody_name", "No", "Text", "Text", "River, reservoir, wetland, or market source"),
            ("fish_species", "Yes", "Text", "Scientific/Common", "Cyprinid species (e.g., Henicorhynchus siamensis, Cyclocheilichthys armatus)"),
            ("fish_tested", "Yes", "Integer", ">= 1", "Number of fish digested/examined by pepsin-HCl"),
            ("fish_ov_positive", "Yes", "Integer", "0 .. fish_tested", "Number of fish positive for OV metacercariae"),
            ("mean_metacercariae_per_fish", "No", "Float", ">= 0", "Mean OV metacercariae intensity per positive fish"),
            ("mean_fish_length_cm", "No", "Float", "> 0 cm", "Mean standard body length (cm)"),
            ("notes", "No", "Text", "Free text", "Season / water level / remarks"),
        ],
        "examples": [
            ["FISH-2026-001", "2026-11-16", "Khon Kaen", "Ubolratana", "Khuean Ubolratana", 16.7745, 102.6194, "Ubolratana Reservoir", "Henicorhynchus siamensis", 60, 21, 14.5, 9.8, "High seasonal metacercariae burden"],
            ["FISH-2026-002", "2026-11-19", "Kalasin", "Yang Talat", "Yang Talat", 16.4012, 103.3688, "Lam Pao Dam Canal", "Cyclocheilichthys armatus", 50, 18, 11.2, 10.4, "Local freshwater market sample"],
            ["FISH-2026-003", "2026-11-22", "Chiang Rai", "Mae Chan", "Mae Chan", 20.1462, 99.8528, "Mae Chan Stream", "Hampala dispar", 40, 5, 4.1, 12.1, "Northern stream tributary"],
        ],
    },
    "human": {
        "filename": "Template_03_Human_OV_Surveillance.xlsx",
        "title": "Human OV Screening, Praziquantel Treatment & Ultrasound Surveillance (Aggregated, PDPA-Safe)",
        "header_color": "BE123C",
        "columns": [
            ("facility_id", "Yes", "Text", "e.g., HOSP-KKN-01", "Hospital / PCU / รพ.สต. code (NO patient PII!)"),
            ("survey_date", "Yes", "Date", "YYYY-MM-DD", "Reporting or screening campaign date"),
            ("province", "Yes", "Text", "Thai or English", "Province name"),
            ("district", "Yes", "Text", "Thai or English", "District / Amphoe name"),
            ("tambon", "Yes", "Text", "Thai or English", "Sub-district / Tambon name"),
            ("lat", "No", "Float", "5.5 to 20.6", "Optional facility/tambon Latitude"),
            ("lon", "No", "Float", "97.2 to 105.7", "Optional facility/tambon Longitude"),
            ("diagnostic_method", "Yes", "Text", "Kato-Katz | FECT | Urine-ELISA", "Laboratory screening method used"),
            ("tested_count", "Yes", "Integer", ">= 1", "Total individuals screened"),
            ("ov_positive_count", "Yes", "Integer", "0 .. tested_count", "Number confirmed OV positive"),
            ("treated_count", "No", "Integer", "0 .. ov_positive_count", "Number receiving Praziquantel treatment"),
            ("us_screened", "No", "Integer", ">= 0", "Number receiving abdominal ultrasound"),
            ("us_pdf_count", "No", "Integer", "0 .. us_screened", "Periductal fibrosis (PDF) detected"),
            ("suspected_cca_count", "No", "Integer", "0 .. us_screened", "Suspected cholangiocarcinoma cases"),
            ("notes", "No", "Text", "Free text", "Campaign notes / CASCAP batch reference"),
        ],
        "examples": [
            ["PCU-KKN-101", "2026-12-01", "Khon Kaen", "Chonnabot", "Chonnabot", 16.0882, 102.5931, "FECT", 450, 112, 98, 220, 31, 4, "CASCAP community screening cohort"],
            ["PCU-SKN-204", "2026-12-02", "Sakon Nakhon", "Phang Khon", "Phang Khon", 17.3910, 103.7204, "Urine-ELISA", 620, 185, 160, 310, 42, 6, "Mobile screening unit"],
            ["PCU-SUR-309", "2026-12-03", "Surin", "Chumphon Buri", "Chumphon Buri", 15.3514, 103.3895, "Kato-Katz", 380, 148, 121, 180, 26, 3, "High-endemic Mun basin subdistrict"],
        ],
    },
    "weather": {
        "filename": "Template_04_TMD_Weather_Station.xlsx",
        "title": "TMD / KKU-MD Weather Station Daily Observation Log",
        "header_color": "1D4ED8",
        "columns": [
            ("station_id", "Yes", "Text", "e.g., KKU-MED-01 / TMD-48381", "Weather station identifier"),
            ("date", "Yes", "Date", "YYYY-MM-DD", "Observation date"),
            ("province", "Yes", "Text", "Thai or English", "Province where station is located"),
            ("lat", "Yes", "Float", "5.5 to 20.6", "Station WGS84 Latitude"),
            ("lon", "Yes", "Float", "97.2 to 105.7", "Station WGS84 Longitude"),
            ("tmean_c", "Yes", "Float", "5.0 to 46.0 °C", "Daily mean air temperature (°C)"),
            ("tmin_c", "Yes", "Float", "0.0 to 40.0 °C", "Daily minimum air temperature (°C)"),
            ("tmax_c", "Yes", "Float", "10.0 to 48.0 °C", "Daily maximum air temperature (°C)"),
            ("rain_mm", "Yes", "Float", ">= 0 mm", "24-hour accumulated rainfall (mm)"),
            ("rh_pct", "No", "Float", "10 to 100 %", "Daily mean relative humidity (%)"),
            ("solar_wm2", "No", "Float", ">= 0 W/m²", "Mean incoming solar radiation (W/m²)"),
            ("wind_ms", "No", "Float", ">= 0 m/s", "Mean wind speed at 10m (m/s)"),
            ("water_temp_c", "No", "Float", "10.0 to 42.0 °C", "Optional co-located shallow water temperature (°C)"),
            ("notes", "No", "Text", "Free text", "Sensor QA flag / station notes"),
        ],
        "examples": [
            ["KKU-MED-01", "2026-12-08", "Khon Kaen", 16.4675, 102.8286, 26.4, 20.8, 32.1, 0.0, 66.5, 485.0, 2.1, 25.6, "KKU Faculty of Medicine HQ sensor"],
            ["KKU-MED-01", "2026-12-09", "Khon Kaen", 16.4675, 102.8286, 25.8, 20.2, 31.4, 2.4, 71.0, 442.0, 2.4, 25.1, "Light evening shower"],
            ["TMD-48327", "2026-12-09", "Chiang Mai", 18.7883, 98.9853, 23.1, 16.9, 29.8, 0.0, 68.2, 460.0, 1.5, 22.3, "Northern synoptic station"],
        ],
    },
}


def _write_workbook(spec: dict[str, Any], out_path: Path) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Survey_Data"

    hdr_fill = PatternFill("solid", fgColor=spec["header_color"])
    hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    ex_fill = PatternFill("solid", fgColor="F8FAFC")
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    cols = spec["columns"]
    for c_idx, (cname, req, dtype, rng, desc) in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=c_idx, value=cname)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border
        ws.column_dimensions[get_column_letter(c_idx)].width = max(16, len(cname) + 5)

    for r_idx, row_vals in enumerate(spec["examples"], start=2):
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.fill = ex_fill
            cell.border = border
            cell.font = Font(name="Calibri", size=10.5)

    ws.freeze_panes = "A2"

    # Sheet 2: Data Dictionary & Instructions
    ws_dict = wb.create_sheet("Data_Dictionary")
    ws_dict.cell(row=1, column=1, value=f"OV-GeoAI-v3 Template: {spec['title']}").font = Font(name="Calibri", size=13, bold=True, color=spec["header_color"])
    ws_dict.cell(row=2, column=1, value="Instructions: Keep row 1 column headers unchanged in 'Survey_Data'. Replace rows 2-4 examples with your real data, save as .xlsx, and upload in the Dashboard 'Data Ingestion & Retrain' tab. Never include patient PII (names/IDs).").font = Font(italic=True, size=10)

    dict_headers = ["Column Name", "Required", "Data Type", "Valid Range / Format", "Description"]
    for c_idx, h in enumerate(dict_headers, start=1):
        cell = ws_dict.cell(row=4, column=c_idx, value=h)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.border = border

    for r_idx, meta in enumerate(cols, start=5):
        for c_idx, val in enumerate(meta, start=1):
            cell = ws_dict.cell(row=r_idx, column=c_idx, value=val)
            cell.border = border
            cell.font = Font(name="Calibri", size=10.5)

    widths = [28, 12, 14, 28, 56]
    for c_idx, w in enumerate(widths, start=1):
        ws_dict.column_dimensions[get_column_letter(c_idx)].width = w

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


def generate_all_templates() -> list[dict[str, Any]]:
    tpl_dir = get_project_root() / "templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for key, spec in TEMPLATE_SPECS.items():
        p = _write_workbook(spec, tpl_dir / spec["filename"])
        results.append({
            "type": key,
            "filename": spec["filename"],
            "title": spec["title"],
            "path": str(p),
            "size_bytes": p.stat().st_size,
            "n_columns": len(spec["columns"]),
        })
    print(f"[templates] Generated {len(results)} standardized Excel templates in {tpl_dir}")
    return results


if __name__ == "__main__":
    generate_all_templates()
