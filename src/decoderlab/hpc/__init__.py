"""Portable, credential-free Slurm HPC script generation and bundle merging."""

from decoderlab.hpc.slurm import SlurmEmitConfig, emit_slurm_scripts, merge_hpc_bundle

__all__ = ["SlurmEmitConfig", "emit_slurm_scripts", "merge_hpc_bundle"]
