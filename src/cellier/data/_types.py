"""Discriminated union of all data store types."""

from typing import Union

from pydantic import Field
from typing_extensions import Annotated

from cellier.data.gaussian_splat._gaussian_splat_memory_store import (
    GaussianSplatMemoryStore,
)
from cellier.data.gaussian_splat._multiscale_memory_store import (
    MultiscaleGaussianSplatMemoryStore,
)
from cellier.data.gaussian_splat._parquet_store import GaussianSplatParquetStore
from cellier.data.graph._graph_memory_store import GraphMemoryStore
from cellier.data.image._image_memory_store import ImageMemoryStore
from cellier.data.image._ome_zarr_image_store import OMEZarrImageDataStore
from cellier.data.image._zarr_multiscale_store import MultiscaleZarrDataStore
from cellier.data.label._label_memory_store import LabelMemoryStore
from cellier.data.label._ome_zarr_label_store import OMEZarrLabelDataStore
from cellier.data.lines._lines_memory_store import LinesMemoryStore
from cellier.data.mesh._mesh_memory_store import MeshMemoryStore
from cellier.data.mesh._mesh_multiscale_store import MultiscaleMeshStore
from cellier.data.points._points_memory_store import PointsMemoryStore

DataStoreType = Annotated[
    Union[
        MultiscaleZarrDataStore,
        ImageMemoryStore,
        OMEZarrImageDataStore,
        LabelMemoryStore,
        OMEZarrLabelDataStore,
        PointsMemoryStore,
        LinesMemoryStore,
        MeshMemoryStore,
        MultiscaleMeshStore,
        GraphMemoryStore,
        MultiscaleGaussianSplatMemoryStore,
        GaussianSplatParquetStore,
        GaussianSplatMemoryStore,
    ],
    Field(discriminator="store_type"),
]
"""Any data store model, told apart by its ``store_type`` field.

The type of the ``DataManager.stores`` values; a saved viewer file uses it to
rebuild each store as the right class.
"""
