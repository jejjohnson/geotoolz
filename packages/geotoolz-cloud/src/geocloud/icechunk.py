"""`geocloud.icechunk` — Icechunk repositories by URI, with the stack's credentials.

Open a repository from ``s3://``, ``gs://``, ``az://``, a local path or
``memory://<name>`` with the credentials `geocloud.credentials` holds for
its bucket, declare and authorise virtual chunk containers, split the
``icechunk://<repository>@<ref>/<group>`` URI a catalog row carries, read
a Dataset at a snapshot, and pick the conflict solver that lets concurrent
writers of disjoint groups both commit (``[icechunk]`` extra).

```python
from geocloud.icechunk import open_dataset, open_repo, parse_uri

repo = open_repo("s3://bkt/s2-site", virtual_prefixes=("s3://public-cogs/",))
ref, group = parse_uri("icechunk://s3://bkt/s2-site@main/scenes/S2A_20260601")
cube, snapshot_id = open_dataset(
    "s3://bkt/s2-cube", ref="train-2026-06", group="cubes/s2"
)
```

`RepoRef` and `parse_uri` need no extra; the other names import
``icechunk`` (and ``xarray``) when called.
"""

from __future__ import annotations

from geocloud._src.icechunk import (
    RepoRef,
    merge_resolver,
    open_dataset,
    open_repo,
    parse_uri,
    resolve,
    virtual_container,
)


__all__ = [
    "RepoRef",
    "merge_resolver",
    "open_dataset",
    "open_repo",
    "parse_uri",
    "resolve",
    "virtual_container",
]
