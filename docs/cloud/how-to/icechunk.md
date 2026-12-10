# Open Icechunk repositories

An [Icechunk](https://icechunk.io/) repository is a transactional Zarr store on object storage. Every commit makes an immutable snapshot with an id, and branches and tags are names for snapshots. `geocloud.icechunk` opens one from a URI with the credentials registered in `geocloud.credentials`, so no package builds Icechunk storage objects or handles bucket credentials itself. Install the `[icechunk]` extra.

```bash
pip install 'geotoolz-cloud[icechunk]'
```

## Open a repository by URI

`open_repo` maps the URI to Icechunk's storage: `s3://bucket/prefix`, `gs://bucket/prefix`, `az://account/container/prefix`, a local path (or `file://`), and `memory://<name>`, one in-memory repository per name in the process. The bucket's credentials come from the same registry `geocloud.store.get_obstore` reads; with none registered, Icechunk's default chain (environment, instance metadata) applies, as in obstore. Pass `create=True` to create the repository when it does not exist.

```python
import icechunk

from geocloud import credentials
from geocloud.icechunk import open_repo

credentials.set_credentials("s3://bkt", region="eu-west-1")     # once per bucket
products: icechunk.Repository = open_repo("s3://bkt/s2-site-products")
scratch: icechunk.Repository = open_repo("memory://scratch", create=True)
```

A local repository is fine for tests and a single writer; Icechunk's local-filesystem storage is not safe for concurrent commits.

## Read virtual chunks

A repository can hold virtual chunks, byte ranges of files elsewhere (for example a public COG bucket). Icechunk reads them only after the reader authorises the URL prefix, so name the prefixes in `virtual_prefixes`. Each one is authorised with the credentials registered for its own root (a local `file://` prefix and an `https://` prefix need none). A read under a prefix that was not authorised fails with Icechunk's `InvalidInputError`.

```python
import icechunk

from geocloud import credentials
from geocloud.icechunk import open_repo

credentials.set_credentials("s3://public-cogs", anonymous=True, region="us-west-2")
scenes: icechunk.Repository = open_repo(
    "s3://bkt/s2-site", virtual_prefixes=("s3://public-cogs/",)
)
```

The container itself is declared in the repository's config by whoever wrote the virtual references; `open_repo` only authorises the reads.

## Name a group at a snapshot

A catalog row names its data with one URI that carries the repository and the ref, so a row taken out of its catalog still says which bytes it means: `icechunk://<repository URI>@<ref>/<group path>`. The ref is a branch, a tag or a snapshot id. `parse_uri` splits it, and `resolve` turns a ref into the snapshot id it names now (a branch first, then a tag, then an id).

```python
from geocloud.icechunk import RepoRef, open_repo, parse_uri, resolve

ref: RepoRef
group: str
ref, group = parse_uri("icechunk://memory://site@main/scenes/S2A_20260601")
# RepoRef(uri='memory://site', ref='main'), 'scenes/S2A_20260601'
snapshot_id: str = resolve(open_repo(ref.uri, create=True), ref.ref)
```

## Read a Dataset at a snapshot

`open_dataset` resolves the ref first and opens a read-only session at that snapshot, so the id it returns is exactly the state it read, even if the branch moves on. With a group it returns that group's lazy Dataset; without one, the whole repository as a DataTree. It takes an `icechunk://` URI too.

```python
import numpy as np
import xarray as xr

from geocloud.icechunk import open_dataset, open_repo

repo = open_repo("memory://cube", create=True)
session = repo.writable_session("main")
cube = xr.Dataset({"t2m": (("time", "y", "x"), np.zeros((4, 3, 5)))})  # (T, H, W) float64
cube.to_zarr(session.store, group="cubes/era5", consolidated=False)
written: str = session.commit("four steps")
repo.create_tag("train-2026-06", written)

inputs: xr.Dataset
snapshot_id: str
inputs, snapshot_id = open_dataset("memory://cube", ref="train-2026-06", group="cubes/era5")
tree: xr.DataTree
tree, snapshot_id = open_dataset("icechunk://memory://cube@main")
```

The snapshot id is what pins a training set to the data it was built from: pass it as a dataset's `store_version`, as in [Pin a training set to a snapshot](https://jejjohnson.github.io/geotoolz/reference/patcher/api/integrations/).

## Pitfalls

- **Register credentials once** with `geocloud.credentials.set_credentials`; see [Register credentials](credentials.md). Static keys, SAS tokens, service-account files and `anonymous=True` reach Icechunk. A credential-provider object, and options Icechunk has no keyword for (`use_azure_cli`), are refused with a `ValueError` naming them.
- **`open_repo` takes the repository's location**, not an `icechunk://` URI; split one with `parse_uri` first.
- **`memory://` repositories live in the process.** They are for tests and examples; a new process starts with none.
