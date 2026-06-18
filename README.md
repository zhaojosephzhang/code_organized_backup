# Code Organization View

This directory is a non-destructive organized view of `/sqfs/home/z6b340/code`.

Rules:
- Original files were not moved.
- Each file here is a symbolic link back to the original file.
- Running jobs that still reference the old paths are unaffected.
- Workflows are grouped into `scripts/`, `jobs/`, `logs/`, `notebooks/`, `docs/`, and `other/`.

Top-level workflow folders:
- `filament`: filament profile analysis and comparison notebook
- `igm_fb`: IGM / fb evolution scripts and batch files
- `halo_storage_catalog`: halo local storage and FoF catalog extraction
- `halo_dm_map`: halo DM map and pipeline jobs
- `density_profiles`: density profile workflows
- `grid_100Mpc`: 100 Mpc grid workflows
- `grid_500Mpc`: 500 Mpc grid workflows
- `box_connection`: light-cone / box connection scripts
- `zoom_in`: zoom-in workflows
- `ray_tracing`: ray tracing workflow
- `agora_galaxy_potential`: AGORA galaxy potential workflow
- `dm_impact_profiles`: DM impact/profile workflows
- `notebooks_and_docs`: shared notebooks and docs
- `utilities_misc`: utilities and tests
- `uncategorized`: files that were not confidently assigned

See `MANIFEST.tsv` for the full mapping.
