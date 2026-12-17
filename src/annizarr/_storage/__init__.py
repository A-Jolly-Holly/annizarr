from __future__ import annotations

from annizarr._storage._backends import (
    explain_open_failure,
    is_icechunk_repo,
    open_repository,
    require_icechunk,
    storage_for,
)
from annizarr._storage._open import (
    BranchRoute,
    check_output_target,
    op_metadata,
    open_input_group,
    open_output_store,
    open_store_rw,
    route_branch,
    split_branch,
    verify_store_shape,
)
from annizarr._storage._uri import (
    bucket_prefix,
    canonical_location,
    is_readonly_path,
    is_remote,
    prepare_output_path,
    scheme,
    scratch_dir,
    store_name,
    store_path,
)

__all__ = [
    "BranchRoute",
    "bucket_prefix",
    "canonical_location",
    "check_output_target",
    "explain_open_failure",
    "is_icechunk_repo",
    "is_readonly_path",
    "is_remote",
    "op_metadata",
    "open_input_group",
    "open_output_store",
    "open_repository",
    "open_store_rw",
    "prepare_output_path",
    "require_icechunk",
    "route_branch",
    "scheme",
    "scratch_dir",
    "split_branch",
    "storage_for",
    "store_name",
    "store_path",
    "verify_store_shape",
]
