# Data

Data stores hold the arrays backing each visual, along with the request and
slice-result types used to fetch data for the current view.

## Common

::: cellier.data.BaseDataStore
::: cellier.data.DataStoreType
::: cellier.data.DatasetInfo
::: cellier.data.RowSection
::: cellier.data.MatrixSection

## Images

::: cellier.data.image.ImageMemoryStore
::: cellier.data.image.MultiscaleZarrDataStore
::: cellier.data.image.OMEZarrImageDataStore
::: cellier.data.image.ChunkRequest

## Labels

::: cellier.data.label.LabelMemoryStore
::: cellier.data.label.OMEZarrLabelDataStore

## Points

::: cellier.data.points.PointsMemoryStore
::: cellier.data.points.PointsSliceRequest
::: cellier.data.points.PointsData

## Lines

::: cellier.data.lines.LinesMemoryStore
::: cellier.data.lines.LinesSliceRequest
::: cellier.data.lines.LinesData

## Meshes

::: cellier.data.mesh.MeshMemoryStore
::: cellier.data.mesh.MultiscaleMeshStore
::: cellier.data.mesh.MeshLevel
::: cellier.data.mesh.MeshSliceRequest
::: cellier.data.mesh.MeshData
::: cellier.data.mesh.MeshSectionData

## Gaussian splats

`GaussianSplatMemoryStore` holds one set of splats in memory, replaced as a
whole on each write.

::: cellier.data.GaussianSplatMemoryStore

A table of single-molecule localizations, with merged levels of detail.
`build_levels` makes a store from a table; see
[Draw single-molecule localizations](../How_To/localizations.md).

::: cellier.data.build_levels
::: cellier.data.estimate_levels
::: cellier.data.estimate_contrast_limits
::: cellier.data.DownsampledAxis
::: cellier.data.SlicedAxis
::: cellier.data.ChannelColumn
::: cellier.data.ColorColumns
::: cellier.data.GaussianSplatDeclaration
::: cellier.data.MultiscaleGaussianSplatMemoryStore
::: cellier.data.GaussianSplatParquetStore

## Graphs

::: cellier.data.graph.GraphMemoryStore
::: cellier.data.graph.GraphSliceRequest
::: cellier.data.graph.GraphData
