from __future__ import annotations

import argparse

from annizarr._core._config import DENSE_CHUNK, AppConfig, ChunkConfig, apply_cli_overrides
from annizarr._core._layout import DEFAULT_CLEVEL


def add_overwrite_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--overwrite", action="store_true", default=None, help="replace an existing output")


def add_consolidate_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--consolidate-metadata",
        action="store_true",
        default=None,
        help="consolidate zarr metadata after writing",
    )


def add_ic_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ic", action="store_true", default=None, help="write through an Icechunk repository")


def add_branch_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--branch",
        default=None,
        metavar="B",
        help="Icechunk branch (default: main): the branch written when the output is Icechunk, created off main "
        "if missing; otherwise the branch read from an Icechunk input. Ignored for plain zarr",
    )


def add_message_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-m",
        "--message",
        default=None,
        metavar="MSG",
        help="Icechunk commit message (default: an auto-generated one naming the op); ignored for plain zarr",
    )


def add_cpus_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cpus",
        type=int,
        help="parallel band workers, up to about 630MB each (default: every core this process may use, "
        "capped by a container CPU limit)",
    )


def add_clevel_arg(parser: argparse.ArgumentParser, *, keeps_source: bool = False) -> None:
    default = "keep the source matrix's" if keeps_source else str(DEFAULT_CLEVEL)
    parser.add_argument(
        "--clevel",
        type=int,
        metavar="N",
        help=f"Blosc-zstd compression level for new matrix arrays, 0-9, 0 = uncompressed (default: {default})",
    )


def add_chunk_args(parser: argparse.ArgumentParser) -> None:
    nnz = ChunkConfig().nnz_chunk
    parser.add_argument(
        "--row-chunk",
        type=int,
        metavar="N",
        help=f"rows per chunk: exact for dense output (default: {DENSE_CHUNK}); for csr, about N cells' worth of "
        f"nonzeros per chunk (default: {nnz} nonzeros). Not for csc.",
    )
    parser.add_argument(
        "--col-chunk",
        type=int,
        metavar="N",
        help=f"columns per chunk: exact for dense output (default: {DENSE_CHUNK}); for csc, about N genes' worth of "
        f"nonzeros per chunk (default: {nnz} nonzeros). Not for csr.",
    )


def add_autoshard_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--auto-shard",
        dest="auto_shard",
        action="store_true",
        default=None,
        help="shard the anndata-written elements and the 1-D sparse arrays with zarr's automatic shard shape "
        "(default: off)",
    )


def reject_off_axis_chunks(parser: argparse.ArgumentParser, args: argparse.Namespace, layout: str) -> None:
    # convert/add-layer know the output layout up front, so a chunk flag for the wrong sparse axis
    # is a usage error here; rechunk learns the layout from the store and only warns at write time
    if layout == "csr" and getattr(args, "col_chunk", None) is not None:
        parser.error("--col-chunk does not apply to csr output (chunks follow rows); use --row-chunk")
    if layout == "csc" and getattr(args, "row_chunk", None) is not None:
        parser.error("--row-chunk does not apply to csc output (chunks follow columns); use --col-chunk")


def build_config(args: argparse.Namespace) -> AppConfig:
    # overlays whichever override flags the calling subcommand's parser defined onto the
    # defaults; flags absent from args are simply skipped
    return apply_cli_overrides(
        AppConfig(),
        overwrite=getattr(args, "overwrite", None),
        consolidate_metadata=getattr(args, "consolidate_metadata", None),
        layout=getattr(args, "layout", None),
        row_chunk=getattr(args, "row_chunk", None),
        col_chunk=getattr(args, "col_chunk", None),
        auto_shard=getattr(args, "auto_shard", None),
        clevel=getattr(args, "clevel", None),
        cpus=getattr(args, "cpus", None),
        lazy=getattr(args, "lazy", None),
        backend=("icechunk" if getattr(args, "ic", False) else None),
        sort_by=getattr(args, "sort_by", None),
        obs_columns=getattr(args, "obs_columns", None),
    )
