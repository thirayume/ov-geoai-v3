"""
OV-GeoAI-v3 Configuration & Geographic Reference Utilities
===========================================================
Centralized YAML config loaders, environment-variable path overrides
(`OV_WEATHER_ROOT`, `OV_TAMBON_GEOJSON`), GPU/CPU device selection, and
canonical Thai province / 6-region / 7-river-basin mappings.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

# ── Canonical Thai -> English province crosswalk (77 provinces) ──────────────
THAI_TO_EN_PROVINCE: dict[str, str] = {
    "กระบี่": "Krabi",
    "กรุงเทพมหานคร": "Bangkok",
    "กาญจนบุรี": "Kanchanaburi",
    "กาฬสินธุ์": "Kalasin",
    "กำแพงเพชร": "Kamphaeng Phet",
    "ขอนแก่น": "Khon Kaen",
    "จันทบุรี": "Chanthaburi",
    "ฉะเชิงเทรา": "Chachoengsao",
    "ชลบุรี": "Chon Buri",
    "ชัยนาท": "Chai Nat",
    "ชัยภูมิ": "Chaiyaphum",
    "ชุมพร": "Chumphon",
    "เชียงราย": "Chiang Rai",
    "เชียงใหม่": "Chiang Mai",
    "ตรัง": "Trang",
    "ตราด": "Trat",
    "ตาก": "Tak",
    "นครนายก": "Nakhon Nayok",
    "นครปฐม": "Nakhon Pathom",
    "นครพนม": "Nakhon Phanom",
    "นครราชสีมา": "Nakhon Ratchasima",
    "นครศรีธรรมราช": "Nakhon Si Thammarat",
    "นครสวรรค์": "Nakhon Sawan",
    "นนทบุรี": "Nonthaburi",
    "นราธิวาส": "Narathiwat",
    "น่าน": "Nan",
    "บึงกาฬ": "Bueng Kan",
    "บุรีรัมย์": "Buriram",
    "ปทุมธานี": "Pathum Thani",
    "ประจวบคีรีขันธ์": "Prachuap Khiri Khan",
    "ปราจีนบุรี": "Prachinburi",
    "ปัตตานี": "Pattani",
    "พระนครศรีอยุธยา": "Phra Nakhon Si Ayutthaya",
    "พะเยา": "Phayao",
    "พังงา": "Phang Nga",
    "พัทลุง": "Phatthalung",
    "พิจิตร": "Phichit",
    "พิษณุโลก": "Phitsanulok",
    "เพชรบุรี": "Phetchaburi",
    "เพชรบูรณ์": "Phetchabun",
    "แพร่": "Phrae",
    "ภูเก็ต": "Phuket",
    "มหาสารคาม": "Maha Sarakham",
    "มุกดาหาร": "Mukdahan",
    "แม่ฮ่องสอน": "Mae Hong Son",
    "ยโสธร": "Yasothon",
    "ยะลา": "Yala",
    "ร้อยเอ็ด": "Roi Et",
    "ระนอง": "Ranong",
    "ระยอง": "Rayong",
    "ราชบุรี": "Ratchaburi",
    "ลพบุรี": "Lop Buri",
    "ลำปาง": "Lampang",
    "ลำพูน": "Lamphun",
    "เลย": "Loei",
    "ศรีสะเกษ": "Sisaket",
    "สกลนคร": "Sakon Nakhon",
    "สงขลา": "Songkhla",
    "สตูล": "Satun",
    "สมุทรปราการ": "Samut Prakan",
    "สมุทรสงคราม": "Samut Songkhram",
    "สมุทรสาคร": "Samut Sakhon",
    "สระแก้ว": "Sa Kaeo",
    "สระบุรี": "Sara Buri",
    "สิงห์บุรี": "Sing Buri",
    "สุโขทัย": "Sukhothai",
    "สุพรรณบุรี": "Suphan Buri",
    "สุราษฎร์ธานี": "Surat Thani",
    "สุรินทร์": "Surin",
    "หนองคาย": "Nong Khai",
    "หนองบัวลำภู": "Nong Bua Lam Phu",
    "อ่างทอง": "Ang Thong",
    "อำนาจเจริญ": "Amnat Charoen",
    "อุดรธานี": "Udon Thani",
    "อุตรดิตถ์": "Uttaradit",
    "อุทัยธานี": "Uthai Thani",
    "อุบลราชธานี": "Ubon Ratchathani",
}

PROVINCE_ALIASES: dict[str, str] = {
    "Bangkok Metropolis": "Bangkok",
    "Krung Thep Maha Nakhon": "Bangkok",
    "Buri Ram": "Buriram",
    "Buri Rum": "Buriram",
    "Chonburi": "Chon Buri",
    "Chainat": "Chai Nat",
    "Lopburi": "Lop Buri",
    "Nong Bua Lamphu": "Nong Bua Lam Phu",
    "Phangnga": "Phang Nga",
    "Phang-nga": "Phang Nga",
    "Phattalung": "Phatthalung",
    "Prachin Buri": "Prachinburi",
    "Saraburi": "Sara Buri",
    "Si Sa Ket": "Sisaket",
    "Singburi": "Sing Buri",
    "Suphanburi": "Suphan Buri",
    "Ayutthaya": "Phra Nakhon Si Ayutthaya",
    "P.Nakhon Si Ayutthaya": "Phra Nakhon Si Ayutthaya",
}

# ── 6 Official Geographic Regions of Thailand (Royal Society / TMD) ──────────
PROVINCE_TO_REGION: dict[str, str] = {
    # North (9)
    "Chiang Mai": "North",
    "Chiang Rai": "North",
    "Lampang": "North",
    "Lamphun": "North",
    "Mae Hong Son": "North",
    "Nan": "North",
    "Phayao": "North",
    "Phrae": "North",
    "Uttaradit": "North",
    # Northeast / Isan (20)
    "Amnat Charoen": "Northeast",
    "Bueng Kan": "Northeast",
    "Buriram": "Northeast",
    "Chaiyaphum": "Northeast",
    "Kalasin": "Northeast",
    "Khon Kaen": "Northeast",
    "Loei": "Northeast",
    "Maha Sarakham": "Northeast",
    "Mukdahan": "Northeast",
    "Nakhon Phanom": "Northeast",
    "Nakhon Ratchasima": "Northeast",
    "Nong Bua Lam Phu": "Northeast",
    "Nong Khai": "Northeast",
    "Roi Et": "Northeast",
    "Sakon Nakhon": "Northeast",
    "Sisaket": "Northeast",
    "Surin": "Northeast",
    "Ubon Ratchathani": "Northeast",
    "Udon Thani": "Northeast",
    "Yasothon": "Northeast",
    # West (5)
    "Kanchanaburi": "West",
    "Phetchaburi": "West",
    "Prachuap Khiri Khan": "West",
    "Ratchaburi": "West",
    "Tak": "West",
    # East (7)
    "Chachoengsao": "East",
    "Chanthaburi": "East",
    "Chon Buri": "East",
    "Prachinburi": "East",
    "Rayong": "East",
    "Sa Kaeo": "East",
    "Trat": "East",
    # Central (22)
    "Ang Thong": "Central",
    "Bangkok": "Central",
    "Chai Nat": "Central",
    "Kamphaeng Phet": "Central",
    "Lop Buri": "Central",
    "Nakhon Nayok": "Central",
    "Nakhon Pathom": "Central",
    "Nakhon Sawan": "Central",
    "Nonthaburi": "Central",
    "Pathum Thani": "Central",
    "Phetchabun": "Central",
    "Phichit": "Central",
    "Phitsanulok": "Central",
    "Phra Nakhon Si Ayutthaya": "Central",
    "Samut Prakan": "Central",
    "Samut Sakhon": "Central",
    "Samut Songkhram": "Central",
    "Sara Buri": "Central",
    "Sing Buri": "Central",
    "Sukhothai": "Central",
    "Suphan Buri": "Central",
    "Uthai Thani": "Central",
    # South (14)
    "Chumphon": "South",
    "Krabi": "South",
    "Nakhon Si Thammarat": "South",
    "Narathiwat": "South",
    "Pattani": "South",
    "Phang Nga": "South",
    "Phatthalung": "South",
    "Phuket": "South",
    "Ranong": "South",
    "Satun": "South",
    "Songkhla": "South",
    "Surat Thani": "South",
    "Trang": "South",
    "Yala": "South",
}

# ── 7 Primary OV Hydrological Basins (+ ChaoPhraya_Other fallback) ───────────
RIVER_BASINS_MAP: dict[str, list[str]] = {
    "Chi": [
        "Chaiyaphum", "Khon Kaen", "Kalasin", "Maha Sarakham",
        "Roi Et", "Yasothon", "Nong Bua Lam Phu", "Udon Thani",
    ],
    "Mun": [
        "Nakhon Ratchasima", "Buriram", "Surin", "Sisaket", "Ubon Ratchathani",
    ],
    "Mekong": [
        "Chiang Rai", "Phayao", "Loei", "Nong Khai", "Bueng Kan",
        "Sakon Nakhon", "Nakhon Phanom", "Mukdahan", "Amnat Charoen",
    ],
    "Ping": [
        "Chiang Mai", "Lamphun", "Mae Hong Son", "Tak", "Kamphaeng Phet",
    ],
    "Wang": [
        "Lampang",
    ],
    "Nan": [
        "Nan", "Uttaradit", "Phitsanulok", "Phichit", "Phetchabun",
    ],
    "Yom": [
        "Phrae", "Sukhothai",
    ],
}

PROVINCE_TO_BASIN: dict[str, str] = {
    prov: basin
    for basin, provs in RIVER_BASINS_MAP.items()
    for prov in provs
}


def normalise_province(name: Any) -> str:
    """Normalise Thai or variant English province names to canonical English."""
    if name is None:
        return "Unknown"
    s = str(name).strip()
    if not s or s.lower() == "nan":
        return "Unknown"
    if s in THAI_TO_EN_PROVINCE:
        s = THAI_TO_EN_PROVINCE[s]
    if s in PROVINCE_ALIASES:
        return PROVINCE_ALIASES[s]
    # Case-insensitive fallback
    lower_map = {k.lower(): v for k, v in PROVINCE_ALIASES.items()}
    if s.lower() in lower_map:
        return lower_map[s.lower()]
    region_lower = {k.lower(): k for k in PROVINCE_TO_REGION}
    if s.lower() in region_lower:
        return region_lower[s.lower()]
    return s


def get_project_root() -> Path:
    """Return the OV-GeoAI-v3 project root directory."""
    return Path(__file__).resolve().parents[2]


def get_weather_root(paths_cfg: Optional[dict[str, Any]] = None) -> Path:
    """Resolve WeatherStation parent root (env OV_WEATHER_ROOT takes precedence)."""
    env_root = os.environ.get("OV_WEATHER_ROOT")
    if env_root:
        return Path(env_root)
    if paths_cfg and paths_cfg.get("weather_root"):
        cfg_root = Path(paths_cfg["weather_root"])
        if cfg_root.exists():
            return cfg_root
    return get_project_root().parent


def resolve_path(path_spec: str | Path, base: Optional[Path] = None) -> Path:
    """Resolve a possibly relative path against `base` (defaults to project root)."""
    p = Path(path_spec)
    if p.is_absolute():
        return p
    return (base or get_project_root()) / p


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_paths() -> dict[str, Any]:
    """
    Load config/paths.yaml and apply runtime environment overrides:
      - OV_WEATHER_ROOT   re-bases v1_root, v2_root, spatial_root, worldclim_root, xworldclim_root
      - OV_TAMBON_GEOJSON overrides spatial.tambon_override when set
    Returns a dictionary containing both raw keys and resolved Path objects under `resolved`.
    """
    proj = get_project_root()
    cfg = _read_yaml(proj / "config" / "paths.yaml")

    weather_root = get_weather_root(cfg)
    env_weather = os.environ.get("OV_WEATHER_ROOT")
    if env_weather:
        cfg["weather_root"] = str(weather_root)
        cfg["project_root"] = str(proj)
        cfg["v1_root"] = str(weather_root / "OV-Climate-Thesis")
        cfg["v2_root"] = str(weather_root / "OV-AI-v2")
        cfg["spatial_root"] = str(weather_root / "THA_adm")
        cfg["worldclim_root"] = str(weather_root / "WorldClim")
        cfg["xworldclim_root"] = str(weather_root / "xWorldClim")
    else:
        # Ensure sibling fallback if drive letter changed without setting env var
        if not Path(cfg.get("project_root", "")).exists():
            cfg["project_root"] = str(proj)
        for key, folder in [
            ("v1_root", "OV-Climate-Thesis"),
            ("v2_root", "OV-AI-v2"),
            ("spatial_root", "THA_adm"),
            ("worldclim_root", "WorldClim"),
            ("xworldclim_root", "xWorldClim"),
        ]:
            if not Path(cfg.get(key, "")).exists():
                sibling = weather_root / folder
                if sibling.exists():
                    cfg[key] = str(sibling)

    tambon_override = os.environ.get("OV_TAMBON_GEOJSON")
    cfg.setdefault("spatial", {})
    cfg["spatial"]["tambon_override"] = tambon_override or None

    # Pre-resolve frequently used paths for ergonomic downstream access
    v1 = Path(cfg["v1_root"])
    v2 = Path(cfg["v2_root"])
    sp = Path(cfg["spatial_root"])
    wc = Path(cfg["worldclim_root"])
    xwc = Path(cfg["xworldclim_root"])

    resolved: dict[str, Path] = {
        "project_root": proj,
        "weather_root": weather_root,
        "v1_root": v1,
        "v2_root": v2,
        "spatial_root": sp,
        "worldclim_root": wc,
        "xworldclim_root": xwc,
    }
    for k, rel in (cfg.get("v1_assets") or {}).items():
        if isinstance(rel, str):
            resolved[f"v1_{k}"] = v1 / rel
    for k, rel in (cfg.get("v2_assets") or {}).items():
        if isinstance(rel, str):
            resolved[f"v2_{k}"] = v2 / rel
    for k, rel in (cfg.get("spatial") or {}).items():
        if isinstance(rel, str):
            resolved[f"spatial_{k}"] = resolve_path(rel, sp)
    for k, rel in (cfg.get("worldclim") or {}).items():
        if isinstance(rel, str):
            resolved[f"worldclim_{k}"] = wc / rel
    for k, rel in (cfg.get("xworldclim") or {}).items():
        if isinstance(rel, str):
            resolved[f"xworldclim_{k}"] = xwc / rel
    for k, rel in (cfg.get("outputs") or {}).items():
        if isinstance(rel, str):
            resolved[k] = proj / rel

    cfg["resolved"] = resolved
    return cfg


@lru_cache(maxsize=4)
def load_species_config(path: Optional[str] = None) -> dict[str, Any]:
    """Load config/species_config.yaml (overridable via path or OV_SPECIES_CONFIG)."""
    cfg_path = Path(
        path
        or os.environ.get("OV_SPECIES_CONFIG")
        or (get_project_root() / "config" / "species_config.yaml")
    )
    return _read_yaml(cfg_path)


@lru_cache(maxsize=4)
def load_model_config(path: Optional[str] = None) -> dict[str, Any]:
    """Load config/model_config.yaml (overridable via path or OV_MODEL_CONFIG)."""
    cfg_path = Path(
        path
        or os.environ.get("OV_MODEL_CONFIG")
        or (get_project_root() / "config" / "model_config.yaml")
    )
    return _read_yaml(cfg_path)


def get_device(prefer_gpu: bool = True) -> str:
    """Return 'cuda' when PyTorch + CUDA are available and preferred, else 'cpu'."""
    if not prefer_gpu or os.environ.get("OV_FORCE_CPU", "").lower() in {"1", "true", "yes"}:
        return "cpu"
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
