# CLI reference

Generated from the argparse definitions by `python docs/gen_cli_reference.py`; `annizarr <command> --help`
prints the same text. `anz` is an alias for `annizarr`.

Global options go before the command: `-v`/`--verbose` (debug logging), `-q`/`--quiet` (warnings only),
`--version`.

## convert

Convert h5ad/10x input(s) into an AnnData zarr (or Icechunk) store

```text
usage: annizarr convert [-h] -o OUTPUT [--from {h5ad,10x}] [--eager] [--layout {csr,csc,dense}]
                        [--cpus CPUS] [--row-chunk N] [--col-chunk N] [--clevel N] [--auto-shard]
                        [--sort-by COL [COL ...]] [--obs-columns COL [COL ...]]
                        [--consolidate-metadata] [--overwrite] [--ic] [--branch B] [-m MSG]
                        INPUT [INPUT ...]

positional arguments:
  INPUT                 input file(s); two or more inputs are concatenated (any mix of registered
                        kinds)

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   output store path or URI
  --from {h5ad,10x}     override content-based format detection
  --eager               load the whole input into memory first; faster for small files (default:
                        stream it band by band)
  --layout {csr,csc,dense}
                        output X layout (default: csr)
  --cpus CPUS           parallel band workers, up to about 630MB each (default: every core this
                        process may use, capped by a container CPU limit)
  --row-chunk N         rows per chunk: exact for dense output (default: 2048); for csr, about N
                        cells' worth of nonzeros per chunk (default: 9000000 nonzeros). Not for
                        csc.
  --col-chunk N         columns per chunk: exact for dense output (default: 2048); for csc, about
                        N genes' worth of nonzeros per chunk (default: 9000000 nonzeros). Not for
                        csr.
  --clevel N            Blosc-zstd compression level for new matrix arrays, 0-9, 0 = uncompressed
                        (default: 3)
  --auto-shard          shard the anndata-written elements and the 1-D sparse arrays with zarr's
                        automatic shard shape (default: off)
  --sort-by COL [COL ...]
                        physically sort rows by these obs column(s), primary key first
  --obs-columns COL [COL ...]
                        project obs to this subset before concatenating (two or more inputs only)
  --consolidate-metadata
                        consolidate zarr metadata after writing
  --overwrite           replace an existing output
  --ic                  write through an Icechunk repository
  --branch B            Icechunk branch (default: main): the branch written when the output is
                        Icechunk, created off main if missing; otherwise the branch read from an
                        Icechunk input. Ignored for plain zarr
  -m, --message MSG     Icechunk commit message (default: an auto-generated one naming the op);
                        ignored for plain zarr
```

## rechunk

Rewrite one matrix with new chunking; stream-copy the rest as-is

```text
usage: annizarr rechunk [-h] -o OUTPUT [--matrix MATRIX] [--row-chunk N] [--col-chunk N]
                        [--clevel N] [--auto-shard] [--cpus CPUS] [--overwrite]
                        [--consolidate-metadata] [--ic] [--branch B] [-m MSG]
                        STORE

positional arguments:
  STORE

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   output store path or URI
  --matrix MATRIX       which matrix to rechunk: X, layers/<name>, or raw/X (default: X)
  --row-chunk N         rows per chunk: exact for dense output (default: 2048); for csr, about N
                        cells' worth of nonzeros per chunk (default: 9000000 nonzeros). Not for
                        csc.
  --col-chunk N         columns per chunk: exact for dense output (default: 2048); for csc, about
                        N genes' worth of nonzeros per chunk (default: 9000000 nonzeros). Not for
                        csr.
  --clevel N            Blosc-zstd compression level for new matrix arrays, 0-9, 0 = uncompressed
                        (default: keep the source matrix's)
  --auto-shard          shard the anndata-written elements and the 1-D sparse arrays with zarr's
                        automatic shard shape (default: off)
  --cpus CPUS           parallel band workers, up to about 630MB each (default: every core this
                        process may use, capped by a container CPU limit)
  --overwrite           replace an existing output
  --consolidate-metadata
                        consolidate zarr metadata after writing
  --ic                  write through an Icechunk repository
  --branch B            Icechunk branch (default: main): the branch written when the output is
                        Icechunk, created off main if missing; otherwise the branch read from an
                        Icechunk input. Ignored for plain zarr
  -m, --message MSG     Icechunk commit message (default: an auto-generated one naming the op);
                        ignored for plain zarr
```

## sort

Physically sort a store's rows by obs column(s) into a new store

```text
usage: annizarr sort [-h] -o OUTPUT --by COL [COL ...] [--cpus CPUS] [--clevel N] [--auto-shard]
                     [--overwrite] [--consolidate-metadata] [--ic] [--branch B] [-m MSG]
                     STORE

positional arguments:
  STORE

options:
  -h, --help            show this help message and exit
  -o, --output OUTPUT   output store path or URI
  --by COL [COL ...]    obs column(s) to sort by, primary key first
  --cpus CPUS           parallel band workers, up to about 630MB each (default: every core this
                        process may use, capped by a container CPU limit)
  --clevel N            Blosc-zstd compression level for new matrix arrays, 0-9, 0 = uncompressed
                        (default: 3)
  --auto-shard          shard the anndata-written elements and the 1-D sparse arrays with zarr's
                        automatic shard shape (default: off)
  --overwrite           replace an existing output
  --consolidate-metadata
                        consolidate zarr metadata after writing
  --ic                  write through an Icechunk repository
  --branch B            Icechunk branch (default: main): the branch written when the output is
                        Icechunk, created off main if missing; otherwise the branch read from an
                        Icechunk input. Ignored for plain zarr
  -m, --message MSG     Icechunk commit message (default: an auto-generated one naming the op);
                        ignored for plain zarr
```

## append

Append another store's cells onto this one, in place

```text
usage: annizarr append [-h] [--drop-derived] [--include-new-obs] [--cpus CPUS] [--branch B]
                       [-m MSG]
                       STORE CELLS

positional arguments:
  STORE
  CELLS

options:
  -h, --help         show this help message and exit
  --drop-derived     consent up front to dropping derived obs-aligned elements (obsm, obsp, layers
                     only the store carries); layers both stores carry are always appended.
                     Without it you are prompted
  --include-new-obs  add obs columns only the cells carry, missing on the existing cells; default:
                     leave them out with a warning
  --cpus CPUS        parallel band workers, up to about 630MB each (default: every core this
                     process may use, capped by a container CPU limit)
  --branch B         Icechunk branch (default: main): the branch written when the output is
                     Icechunk, created off main if missing; otherwise the branch read from an
                     Icechunk input. Ignored for plain zarr
  -m, --message MSG  Icechunk commit message (default: an auto-generated one naming the op);
                     ignored for plain zarr
```

## add-layer

Copy X (or a layer, or raw/X) into a new layer in another layout

```text
usage: annizarr add-layer [-h] --layer LAYER [--matrix MATRIX] [--layout {csc,csr,dense}]
                          [--row-chunk N] [--col-chunk N] [--clevel N] [--auto-shard]
                          [--cpus CPUS] [--overwrite] [--branch B] [-m MSG]
                          STORE

positional arguments:
  STORE

options:
  -h, --help            show this help message and exit
  --layer LAYER         name of the new layer
  --matrix MATRIX       matrix to copy: X, layers/<name>, or raw/X when raw/var matches var
                        (default: X)
  --layout {csc,csr,dense}
                        on-disk layout of the new layer (default: csc, for fast per-gene reads)
  --row-chunk N         rows per chunk: exact for dense output (default: 2048); for csr, about N
                        cells' worth of nonzeros per chunk (default: 9000000 nonzeros). Not for
                        csc.
  --col-chunk N         columns per chunk: exact for dense output (default: 2048); for csc, about
                        N genes' worth of nonzeros per chunk (default: 9000000 nonzeros). Not for
                        csr.
  --clevel N            Blosc-zstd compression level for new matrix arrays, 0-9, 0 = uncompressed
                        (default: 3)
  --auto-shard          shard the anndata-written elements and the 1-D sparse arrays with zarr's
                        automatic shard shape (default: off)
  --cpus CPUS           parallel band workers, up to about 630MB each (default: every core this
                        process may use, capped by a container CPU limit)
  --overwrite           replace an existing output
  --branch B            Icechunk branch (default: main): the branch written when the output is
                        Icechunk, created off main if missing; otherwise the branch read from an
                        Icechunk input. Ignored for plain zarr
  -m, --message MSG     Icechunk commit message (default: an auto-generated one naming the op);
                        ignored for plain zarr
```
