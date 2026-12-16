"""Local configuration for paths to external LaCE data assets."""

from lace.configuration.paths import (
    DEFAULT_NYX_PATH,
    get_data_path,
    get_nyx_path,
    get_path_repo,
    get_paths_config_path,
    set_data_path,
    set_nyx_path,
)
from lace.configuration.versions import NYX_FILE_STEM, NYX_VERSION

__all__ = [
    "NYX_FILE_STEM",
    "NYX_VERSION",
    "DEFAULT_NYX_PATH",
    "get_data_path",
    "get_nyx_path",
    "get_path_repo",
    "get_paths_config_path",
    "set_data_path",
    "set_nyx_path",
]
