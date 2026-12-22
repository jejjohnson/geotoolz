"""Creating an Icechunk collection: its schema and, on Icechunk 3, its indexes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from geocatalog._src._extras import require_extra
from geocatalog._src.backends.icechunk.schema import (
    ROOTS,
    SCHEMA_ATTR,
    CollectionSchema,
)


if TYPE_CHECKING:
    import icechunk


def create_collection(uri: str, schema: CollectionSchema) -> icechunk.Repository:
    """Create an Icechunk collection and write its schema on the root group.

    An Icechunk repository is a versioned Zarr store. The schema and the
    ``scenes``, ``products`` and ``cubes`` groups are written in one commit on
    ``main``, together with the indexes it declares when the
    repository is spec version 3 (Icechunk 3). On Icechunk 2 there are no
    indexes to create.

    Args:
        uri: Where the repository goes: ``s3://``, ``gs://``, ``az://``, a
            local path or ``memory://<name>``. Credentials are the ones
            `geocloud.credentials` holds.
        schema: The collection's cell size, longest interval and fields.

    Returns:
        The open repository.

    Raises:
        FileExistsError: ``uri`` already holds a collection, or a repository
            with groups or attributes of its own. An empty repository, such
            as an interrupted call leaves, is completed.
        ImportError: The ``[icechunk]`` extra is not installed.

    Examples:
        >>> repo = create_collection(
        ...     "memory://create-collection-doc", CollectionSchema(cell_degrees=0.5)
        ... )
        >>> next(iter(repo.ancestry(branch="main"))).message
        'Create the collection'
    """
    feature = "`create_collection`"
    require_extra("icechunk", "icechunk", feature=feature)
    zarr = require_extra("zarr", "icechunk", feature=feature)
    cloud = require_extra("geocloud.icechunk", "icechunk", feature=feature)

    repo = cloud.open_repo(uri, create=True)
    session = repo.writable_session("main")
    root = zarr.open_group(session.store, mode="a")
    if SCHEMA_ATTR in root.attrs:
        raise FileExistsError(f"{uri} already holds a collection")
    if len(root.attrs) or next(iter(root.members()), None) is not None:
        raise FileExistsError(f"{uri} holds a repository that is not empty")
    root.attrs[SCHEMA_ATTR] = schema.to_attrs()
    for name in ROOTS:
        # Two writers that both create a parent group conflict on Icechunk 2.
        root.create_group(name)
    if int(repo.spec_version) >= 3:
        for definition in schema.index_definitions():
            session.create_index(**definition)
    session.commit("Create the collection")
    return repo
