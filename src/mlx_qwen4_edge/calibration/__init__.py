"""P0-2 / P0-4 calibration: unrotated Hessian storage, disjoint corpus, Mac stats collector."""

from mlx_qwen4_edge.calibration.collect_stats import (
    ACTIVITY_FILE,
    SUMMARY_FILE,
    LayerAccumulator,
    collect_calibration_stats,
    moe_layer_indices,
    run_calibration,
)
from mlx_qwen4_edge.calibration.corpus import (
    CalibCorpus,
    CalibDoc,
    CalibrationOverlapError,
    assert_disjoint_from_eval,
    build_calib_corpus,
    load_calib_file,
    parse_calib_lines,
)
from mlx_qwen4_edge.calibration.hessian_io import (
    LayerStats,
    layer_file,
    load_layer_arrays,
    pack_upper_tri,
    save_layer_stats,
    unpack_upper_tri,
    validate_layer_file,
)

__all__ = [
    "ACTIVITY_FILE",
    "SUMMARY_FILE",
    "CalibCorpus",
    "CalibDoc",
    "CalibrationOverlapError",
    "LayerAccumulator",
    "LayerStats",
    "assert_disjoint_from_eval",
    "build_calib_corpus",
    "collect_calibration_stats",
    "layer_file",
    "load_calib_file",
    "load_layer_arrays",
    "moe_layer_indices",
    "pack_upper_tri",
    "parse_calib_lines",
    "run_calibration",
    "save_layer_stats",
    "unpack_upper_tri",
    "validate_layer_file",
]
