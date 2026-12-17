from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from annizarr._core._config import AppConfig, resolve_backend_cfg
from annizarr._core._runtime import configure_runtime, stage
from annizarr._core._sorting import sort_scratch_dir, stream_sorted_store
from annizarr._core._validation import require_matrix
from annizarr._sources import open_source
from annizarr._sources._readers import ConcatReader, as_reader
from annizarr._storage import (
    check_output_target,
    op_metadata,
    open_output_store,
    store_name,
    store_path,
)
from annizarr._writers import write_matrix
from annizarr._writers._encoding import set_anndata_root_attrs, write_elem, write_frame, write_settings
from annizarr._writers._sparse import _local_tmp_dir
from annizarr.errors import AnzError, ConversionError
from annizarr.ops._result import OpResult

if TYPE_CHECKING:
    from collections.abc import Sequence

    import anndata as ad

    from annizarr._sources._base import Source
    from annizarr._sources._readers import Reader
    from annizarr.typing import PathLike, StoreLike

logger = logging.getLogger(__name__)


def concat(
    paths: Sequence[PathLike],
    *,
    output: StoreLike,
    cfg: AppConfig | None = None,
    branch: str | None = None,
    message: str | None = None,
) -> OpResult:
    """Concatenate multiple inputs along obs (rows) into a single zarr store (X/obs/var only).

    Inputs are opened through :func:`~annizarr.sources.open_source` (any registered kind —
    h5ad, 10x, or a custom source — so, e.g., a 10x file and an h5ad can be mixed); their X
    (any of dense, CSR, CSC, eager or lazy) is stacked by a
    :class:`~annizarr._sources._readers.ConcatReader` and written once through the normal
    writer dispatch, so the output format is unrestricted (dense, CSR, or CSC).
    """
    import pandas as pd

    if cfg is None:
        cfg = AppConfig()
    if not paths:
        raise ConversionError("concat requires at least one input file.")

    cfg = resolve_backend_cfg(cfg)
    configure_runtime(cfg.chunks.cpus)

    output_path = output
    if cfg.grouping.enabled:
        sort_scratch_dir(output_path, cfg)
    check_output_target(output_path, cfg)

    labels = [str(p) for p in paths]
    sources: list[Source] = []
    try:
        for p in paths:
            sources.append(open_source(p, cfg))
        adatas: list[ad.AnnData] = [s.adata for s in sources]

        ref_var_names = adatas[0].var_names
        ref_var = adatas[0].var
        n_vars = adatas[0].n_vars
        for i, a in enumerate(adatas[1:], start=1):
            if a.n_vars != n_vars or not (a.var_names == ref_var_names).all():
                raise ConversionError(
                    f"var mismatch in {labels[i]}: expected {n_vars} vars matching "
                    f"{labels[0]}, got {a.n_vars} (names+order must be identical)."
                )

        obs_columns = list(cfg.concat.obs_columns)
        if obs_columns:
            for i, a in enumerate(adatas):
                missing = [c for c in obs_columns if c not in a.obs.columns]
                if missing:
                    raise ConversionError(
                        f"obs columns not found in {labels[i]}: {missing}. "
                        f"Requested via obs_columns; available: {list(a.obs.columns)}."
                    )
                dropped = [c for c in a.obs.columns if c not in obs_columns]
                if dropped:
                    logger.warning(
                        f"[{labels[i]}] dropping {len(dropped)} obs column(s) not in obs_columns: {dropped}."
                    )
            # a categorical column with mismatched categories/dtype across inputs would
            # silently coerce to a string array on concat (dropping the compact `codes`
            # encoding); fail loudly instead.
            for c in obs_columns:
                is_cat = [isinstance(a.obs[c].dtype, pd.CategoricalDtype) for a in adatas]
                if not any(is_cat):
                    continue
                if not all(is_cat):
                    have = [labels[i] for i, v in enumerate(is_cat) if v]
                    lack = [labels[i] for i, v in enumerate(is_cat) if not v]
                    raise ConversionError(
                        f"obs column '{c}' is categorical in {have} but not in {lack}; "
                        f"concatenating would coerce it to a string array (dropping the "
                        f"categorical encoding). Make '{c}' categorical in all inputs, or "
                        f"drop it from obs_columns."
                    )
                cat0 = set(adatas[0].obs[c].cat.categories)
                bad = [labels[i] for i, a in enumerate(adatas) if set(a.obs[c].cat.categories) != cat0]
                if bad:
                    raise ConversionError(
                        f"obs column '{c}' has mismatched categorical categories across "
                        f"inputs ({bad} differ from {labels[0]}); concatenating would "
                        f"coerce it to a string array (dropping the categorical encoding). "
                        f"Reconcile the categories (union them) across inputs, or drop "
                        f"'{c}' from obs_columns."
                    )
        else:
            ref_obs_cols = list(adatas[0].obs.columns)
            for i, a in enumerate(adatas[1:], start=1):
                if list(a.obs.columns) != ref_obs_cols:
                    raise ConversionError(
                        f"obs schema mismatch in {labels[i]}: expected columns {ref_obs_cols}, "
                        f"got {list(a.obs.columns)}."
                    )

        for s_ in sources:
            require_matrix(s_.adata, x=s_.x)

        n_obs_each = [a.n_obs for a in adatas]
        n_obs_total = sum(n_obs_each)

        if obs_columns:
            obs_concat = pd.concat([a.obs[obs_columns] for a in adatas], axis=0)
            for c in obs_columns:
                in_dtypes = {str(a.obs[c].dtype) for a in adatas}
                out_dtype = str(obs_concat[c].dtype)
                if in_dtypes != {out_dtype}:
                    logger.warning(f"obs column '{c}' coerced on concat: {sorted(in_dtypes)} -> {out_dtype}.")
        else:
            obs_concat = pd.concat([a.obs for a in adatas], axis=0)

        logger.info(
            f"Concatenating {len(paths)} inputs → {output_path} (n_obs={n_obs_total}, n_vars={n_vars}, {cfg.io.layout})"
        )
        t0 = time.perf_counter()
        metadata = op_metadata("concat", source=[store_name(p) for p in paths])

        if cfg.grouping.enabled:
            sort_by = cfg.grouping.sort_by
            sort_tmp_dir = sort_scratch_dir(output_path, cfg)
            sorted_readers: list[Reader] = []
            try:
                Path(sort_tmp_dir).mkdir(parents=True, exist_ok=True)
                sorted_readers.extend(as_reader(s_.x, cfg=cfg, tmp_dir=sort_tmp_dir) for s_ in sources)
                snapshot_id = stream_sorted_store(
                    ConcatReader(sorted_readers),
                    obs_concat,
                    ref_var,
                    {},
                    {},
                    {},
                    {},
                    output_path,
                    cfg,
                    sort_by=sort_by,
                    commit_message=message
                    or f"annizarr concat (sorted by {','.join(sort_by)}) → {store_name(output_path)}",
                    commit_metadata=metadata,
                    branch=branch,
                )
            finally:
                for r in sorted_readers:
                    r.close()
            return OpResult(path=store_path(output_path), n_obs=n_obs_total, n_vars=n_vars, snapshot_id=snapshot_id)

        commit_message = message or f"annizarr concat → {store_name(output_path)}"
        out = open_output_store(
            output_path,
            cfg,
            commit_message=commit_message,
            commit_metadata=metadata,
            branch=branch,
            expected_shape=(n_obs_total, n_vars),
        )
        readers: list[Reader] = []
        try:
            try:
                tmp_dir = _local_tmp_dir(out.root)
                readers.extend(as_reader(s_.x, cfg=cfg, tmp_dir=tmp_dir) for s_ in sources)
                set_anndata_root_attrs(out.root)

                with write_settings(cfg.chunks.auto_shard):
                    with stage("Writing metadata (obs, var, empty obsm/varm/uns/obsp/varp)"):
                        write_frame(out.root, "obs", obs_concat)
                        write_frame(out.root, "var", ref_var)
                        write_elem(out.root, "uns", {})
                        write_elem(out.root, "obsm", {})
                        write_elem(out.root, "varm", {})
                        write_elem(out.root, "obsp", {})
                        write_elem(out.root, "varp", {})

                    concat_reader = ConcatReader(readers)
                    with stage(f"Writing X (n_obs={n_obs_total}, n_vars={n_vars}, {cfg.io.layout})"):
                        write_matrix(out.root, "X", concat_reader, cfg)
            finally:
                # close (and clean up any lazy-CSC temp dir) BEFORE finalize's atomic swap, so a
                # leftover temp dir under the staging root never rides along into the finalized
                # store (see as_reader's tmp_dir, staged under out.root itself).
                for r in readers:
                    r.close()

            snapshot_id = out.finalize()
        except BaseException:
            out.abort()
            raise
        logger.info(f"Done in {time.perf_counter() - t0:.1f}s")
        return OpResult(path=store_path(output_path), n_obs=n_obs_total, n_vars=n_vars, snapshot_id=snapshot_id)

    except AnzError:
        raise
    except Exception as e:
        raise ConversionError(f"Failed to concatenate inputs: {e}") from e
    finally:
        for s in sources:
            s.close()
