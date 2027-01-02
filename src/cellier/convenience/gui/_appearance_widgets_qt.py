"""Qt view layer for the shared appearance-control specs.

The Qt half of what ``convenience/gui/_appearance_widgets.py`` does for
anywidget: a dispatch table from ``ControlSpec.kind`` to a widget class.  The
decision of *which* controls, in what order, seeded with what, is made once in
``convenience.layout._shared.appearance_specs`` and shared by both.

It lived inside ``layout/_qt_renderer.py`` until the two halves were put side
by side, which is what made their symmetry visible.

Builders take no ``parent``: every widget built here is added to a layout
immediately, and Qt reparents it then.
"""

from __future__ import annotations

# Each builder takes ``visual_ids`` -- one id on a ``Viewer``, the four panel
# siblings on an ``OrthoViewer``.  Every widget below accepts either shape via
# ``normalize_visual_ids``, so the fan-out costs the builders nothing.


def _qt_image(spec, visual_ids, controller):
    from cellier.gui._image_controls import display_seed
    from cellier.gui.qt.visuals import QtImageControls

    # Seeded now and then followed: DimsChangedEvent fires only on a change.
    scene_ids, n_displayed = display_seed(controller, visual_ids)
    return QtImageControls(
        visual_ids,
        spec.values,
        title=spec.title,
        n_displayed_dimensions=n_displayed,
        scene_ids=scene_ids,
    )


def _qt_gaussian_splat(spec, visual_ids, controller):
    from cellier.gui._mesh_section import section_display_seed
    from cellier.gui.qt.visuals import QtGaussianSplatControls

    # Seeded now and then followed: DimsChangedEvent fires only on a change.
    return QtGaussianSplatControls(
        visual_ids,
        spec.values["model"],
        title=spec.title,
        displayed_dimensions=section_display_seed(controller, visual_ids),
    )


def _qt_level_of_detail(spec, visual_ids, controller):
    from cellier.gui._image_controls import display_seed
    from cellier.gui.qt.visuals import QtLevelOfDetailControls

    # The checkbox edits the setting of the view shown: seeded, then followed.
    scene_ids, n_displayed = display_seed(controller, visual_ids)
    return QtLevelOfDetailControls(
        visual_ids,
        spec.values,
        title=spec.title,
        n_displayed_dimensions=n_displayed,
        scene_ids=scene_ids,
    )


def _qt_loading(spec, visual_ids, controller):
    from cellier.gui.qt.visuals import QtLoadingIndicator

    return QtLoadingIndicator(
        visual_ids,
        initial={vid: controller.loading_progress(vid) for vid in visual_ids},
        levels=spec.values.get("levels", False),
        title=spec.title,
    )


def _qt_loading_config(spec, visual_ids, controller):
    from cellier.gui.qt.visuals import QtLoadingConfigControls

    return QtLoadingConfigControls(
        visual_ids,
        loading=spec.values["loading"],
        n_levels=spec.values["n_levels"],
        title=spec.title,
    )


def _qt_lod_config(spec, visual_ids, controller):
    from cellier.gui.qt.visuals import QtLodConfigControls

    return QtLodConfigControls(visual_ids, lod=spec.values["lod"], title=spec.title)


def _qt_mesh_section(spec, visual_ids, controller):
    from cellier.gui._mesh_section import section_display_seed
    from cellier.gui.qt.visuals import QtMeshSectionControls

    # Seeded now and then followed: DimsChangedEvent fires only on a change.
    return QtMeshSectionControls(
        visual_ids,
        section=spec.values["section"],
        title=spec.title,
        displayed_dimensions=section_display_seed(controller, visual_ids),
    )


def _qt_clipping_planes(spec, visual_ids, controller, gizmo=None):
    """The clipping planes control.

    *gizmo* is the ``(visual_id, canvas_id)`` the viewer named for the
    control's gizmo toggle, or ``None`` for a control with no toggle.
    """
    from cellier.gui._clipping_planes import (
        get_axis_bounds_from_store,
        get_clipping_plane_gizmo_data,
    )
    from cellier.gui.qt.visuals import QtClippingPlanesControls

    gizmo_data = (
        {} if gizmo is None else get_clipping_plane_gizmo_data(controller, *gizmo)
    )
    return QtClippingPlanesControls(
        visual_ids,
        title=spec.title,
        bounds_source=get_axis_bounds_from_store(controller, spec.values),
        **gizmo_data,
        **spec.values,
    )


def _qt_render_planes(spec, visual_ids, controller, target=None):
    """The render planes control.

    *target* is the ``RenderPlanesTarget`` the viewer named: the canvas of
    the gizmo toggle (``None`` for no toggle) and why the control is
    disabled.  The control reads the scene through the controller.
    """
    from cellier.gui._render_planes import (
        get_render_plane_gizmo_data,
        get_render_planes_data_from_visual,
    )
    from cellier.gui.qt.visuals import QtRenderPlanesControls

    canvas_id = None if target is None else target.canvas_id
    data = get_render_planes_data_from_visual(
        controller, visual_ids[0], blocked=None if target is None else target.blocked
    )
    if canvas_id is not None:
        data.update(get_render_plane_gizmo_data(controller, visual_ids[0], canvas_id))
    return QtRenderPlanesControls(visual_ids, title=spec.title, **data)


def _qt_aabb(spec, visual_ids, controller):
    from cellier.gui.qt.visuals import QtAABBWidget

    return QtAABBWidget(
        visual_ids,
        initial_enabled=spec.values["initial_enabled"],
        initial_line_width=spec.values["initial_line_width"],
        initial_color=spec.values["initial_color"],
        title=spec.title,
    )


def _qt_field_control(spec, visual_ids, controller):
    """Build any of the 23 single-field controls from the shared table.

    One builder rather than 22 dispatch entries: the layer-3 classes have a
    uniform constructor (``initial_value=``, plus ``choices=`` for a combo),
    so the only thing that varies is which class, and that is a table lookup
    (``cellier.gui._appearance_fields.APPEARANCE_FIELD_WIDGETS``).
    """
    from cellier.gui._appearance_fields import field_widget_class

    widget_class = field_widget_class(spec.kind, "qt")
    kwargs = {"initial_value": spec.values["initial_value"]}
    if "choices" in spec.values:
        kwargs["choices"] = spec.values["choices"]
    return widget_class(visual_ids, parent=None, **kwargs)


def _qt_dataset_info(spec, visual_ids, controller):
    """Build the read-only dataset-info block.

    Takes neither *visual_ids* nor *controller*: it displays what the spec
    handed it and drives nothing, which is why ``STATIC_CONTROL_KINDS`` keeps
    it off the bus.

    The spec carries either an ``info`` (a store's sectioned self-description)
    or flat ``rows`` (the hand-authored escape hatch); the widget has a
    constructor for each.
    """
    from cellier.gui.qt import QtDatasetInfo

    if "info" in spec.values:
        return QtDatasetInfo.from_info(
            spec.values["info"], title=spec.title, parent=None
        )
    return QtDatasetInfo(spec.values["rows"], title=spec.title, parent=None)


def _qt_visual_outline(spec, visual_ids, controller):
    from cellier.gui.qt.render import QtVisualOutlineControls

    return QtVisualOutlineControls(
        visual_ids,
        spec.values,
        palette=spec.values.get("palette", ()),
        parent=None,
    )


def _qt_labels_outline(spec, visual_ids, controller):
    from cellier.gui.qt.render import QtLabelsOutlineControls

    return QtLabelsOutlineControls(
        visual_ids,
        spec.values,
        palette=spec.values.get("palette", ()),
        parent=None,
    )


def _qt_visual_occlusion(spec, visual_ids, controller):
    from cellier.gui.qt.render import QtVisualOcclusionControls

    return QtVisualOcclusionControls(visual_ids, spec.values, parent=None)


def _qt_visual_picking(spec, visual_ids, controller):
    from cellier.gui.qt.render import QtVisualPickingControls

    return QtVisualPickingControls(visual_ids, spec.values, parent=None)


def _qt_trail(spec, visual_ids, controller):
    from cellier.gui.qt.visuals import QtTrailControls

    return QtTrailControls(
        visual_ids, spec.values["axes"], spec.values["trail"], title=spec.title
    )


QT_BUILDERS = {
    "image": _qt_image,
    "multiscale_gaussian_splat": _qt_gaussian_splat,
    "level_of_detail": _qt_level_of_detail,
    "trail": _qt_trail,
    "aabb": _qt_aabb,
    "loading": _qt_loading,
    "loading_config": _qt_loading_config,
    "mesh_section": _qt_mesh_section,
    "clipping_planes": _qt_clipping_planes,
    "render_planes": _qt_render_planes,
    "lod_config": _qt_lod_config,
    "visual_outline": _qt_visual_outline,
    "labels_outline": _qt_labels_outline,
    "visual_occlusion": _qt_visual_occlusion,
    "visual_picking": _qt_visual_picking,
    "dataset_info": _qt_dataset_info,
}
"""``ControlSpec.kind`` -> Qt widget constructor."""
