"""Shared configuration, path resolution, and Thai geographic lookup utilities."""
from .config import (
    PROVINCE_ALIASES,
    PROVINCE_TO_BASIN,
    PROVINCE_TO_REGION,
    THAI_TO_EN_PROVINCE,
    get_device,
    get_project_root,
    get_weather_root,
    load_model_config,
    load_paths,
    load_species_config,
    normalise_province,
    resolve_path,
)

__all__ = [
    "PROVINCE_ALIASES",
    "PROVINCE_TO_BASIN",
    "PROVINCE_TO_REGION",
    "THAI_TO_EN_PROVINCE",
    "get_device",
    "get_project_root",
    "get_weather_root",
    "load_model_config",
    "load_paths",
    "load_species_config",
    "normalise_province",
    "resolve_path",
]
