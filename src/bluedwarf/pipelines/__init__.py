"""Candidate selection, cross-matching, and anomaly-scoring pipelines."""

from bluedwarf.pipelines.dwarfs import (
    BlackDwarfConfig,
    BlueDwarfConfig,
    CatwiseBlackDwarfConfig,
    build_gaia_black_dwarf_adql,
    build_gaia_blue_dwarf_adql,
    select_black_dwarf_candidates,
    select_blue_dwarf_candidates,
    select_catwise_black_dwarf_candidates,
)
from bluedwarf.pipelines.dyson import (
    DysonSwarmConfig,
    build_gaia_dyson_adql,
    compute_wise_colors,
    select_dyson_swarm_candidates,
)
from bluedwarf.pipelines.hr_loci import (
    MS_BP_RP_GRID,
    MS_MG_GRID,
    WD_BP_RP_GRID,
    WD_MG_GRID,
    compute_hr_features,
    main_sequence_mg,
    white_dwarf_mg,
)

__all__ = [
    "MS_BP_RP_GRID",
    "MS_MG_GRID",
    "WD_BP_RP_GRID",
    "WD_MG_GRID",
    "BlackDwarfConfig",
    "BlueDwarfConfig",
    "CatwiseBlackDwarfConfig",
    "DysonSwarmConfig",
    "build_gaia_black_dwarf_adql",
    "build_gaia_blue_dwarf_adql",
    "build_gaia_dyson_adql",
    "compute_hr_features",
    "compute_wise_colors",
    "main_sequence_mg",
    "select_black_dwarf_candidates",
    "select_blue_dwarf_candidates",
    "select_catwise_black_dwarf_candidates",
    "select_dyson_swarm_candidates",
    "white_dwarf_mg",
]
