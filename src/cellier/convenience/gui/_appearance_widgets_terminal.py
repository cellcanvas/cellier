"""The terminal's view layer for the shared appearance-control specs.

What ``_appearance_widgets_qt.py`` is for Qt: from ``ControlSpec.kind`` to a
widget.  Single-field controls come from the shared table instead.
"""

from __future__ import annotations


def _image(spec, visual_ids, controller):
    from cellier.gui._image_controls import display_seed
    from cellier.gui.terminal.visuals import TerminalImageControls

    # Seeded now and then followed: DimsChangedEvent fires only on a change.
    scene_ids, n_displayed = display_seed(controller, visual_ids)
    return TerminalImageControls(
        visual_ids,
        spec.values,
        title=spec.title,
        n_displayed_dimensions=n_displayed,
        scene_ids=scene_ids,
    )


def _gaussian_splat(spec, visual_ids, controller):
    from cellier.gui._mesh_section import section_display_seed
    from cellier.gui.terminal.visuals import TerminalGaussianSplatControls

    # Seeded now and then followed: DimsChangedEvent fires only on a change.
    return TerminalGaussianSplatControls(
        visual_ids,
        spec.values["model"],
        title=spec.title,
        displayed_dimensions=section_display_seed(controller, visual_ids),
    )


def _level_of_detail(spec, visual_ids, controller):
    from cellier.gui._image_controls import display_seed
    from cellier.gui.terminal.visuals import TerminalLevelOfDetailControls

    scene_ids, n_displayed = display_seed(controller, visual_ids)
    return TerminalLevelOfDetailControls(
        visual_ids,
        spec.values,
        title=spec.title,
        n_displayed_dimensions=n_displayed,
        scene_ids=scene_ids,
    )


def _loading(spec, visual_ids, controller):
    from cellier.gui.terminal.visuals import TerminalLoadingIndicator

    return TerminalLoadingIndicator(
        visual_ids,
        initial={vid: controller.loading_progress(vid) for vid in visual_ids},
        levels=spec.values.get("levels", False),
        title=spec.title,
    )


def _dataset_info(spec, visual_ids, controller):
    from cellier.gui.terminal._dataset_info import TerminalDatasetInfo

    if "info" in spec.values:
        return TerminalDatasetInfo.from_info(spec.values["info"], title=spec.title)
    return TerminalDatasetInfo(spec.values["rows"], title=spec.title)


def _loading_config(spec, visual_ids, controller):
    from cellier.gui.terminal.visuals import TerminalLoadingConfigControls

    return TerminalLoadingConfigControls(
        visual_ids,
        loading=spec.values["loading"],
        n_levels=spec.values["n_levels"],
        title=spec.title,
    )


def _lod_config(spec, visual_ids, controller):
    from cellier.gui.terminal.visuals import TerminalLodConfigControls

    return TerminalLodConfigControls(
        visual_ids, lod=spec.values["lod"], title=spec.title
    )


def _mesh_section(spec, visual_ids, controller):
    from cellier.gui._mesh_section import section_display_seed
    from cellier.gui.terminal.visuals import TerminalMeshSectionControls

    # Seeded now and then followed: DimsChangedEvent fires only on a change.
    return TerminalMeshSectionControls(
        visual_ids,
        section=spec.values["section"],
        title=spec.title,
        displayed_dimensions=section_display_seed(controller, visual_ids),
    )


def _clipping_planes(spec, visual_ids, controller, gizmo=None):
    """The clipping planes control.

    *gizmo* is the ``(visual_id, canvas_id)`` the viewer named for the
    control's gizmo toggle, or ``None`` for a control with no toggle.
    """
    from cellier.gui._clipping_planes import (
        get_axis_bounds_from_store,
        get_clipping_plane_gizmo_data,
    )
    from cellier.gui.terminal.visuals import TerminalClippingPlanesControls

    gizmo_data = (
        {} if gizmo is None else get_clipping_plane_gizmo_data(controller, *gizmo)
    )
    return TerminalClippingPlanesControls(
        visual_ids,
        title=spec.title,
        bounds_source=get_axis_bounds_from_store(controller, spec.values),
        **gizmo_data,
        **spec.values,
    )


def _render_planes(spec, visual_ids, controller, target=None):
    """The render planes control.

    *target* is the ``RenderPlanesTarget`` the viewer named: the canvas of
    the gizmo toggle (``None`` for no toggle) and why the control is
    disabled.  The control reads the scene through the controller.
    """
    from cellier.gui._render_planes import (
        get_render_plane_gizmo_data,
        get_render_planes_data_from_visual,
    )
    from cellier.gui.terminal.visuals import TerminalRenderPlanesControls

    canvas_id = None if target is None else target.canvas_id
    data = get_render_planes_data_from_visual(
        controller, visual_ids[0], blocked=None if target is None else target.blocked
    )
    if canvas_id is not None:
        data.update(get_render_plane_gizmo_data(controller, visual_ids[0], canvas_id))
    return TerminalRenderPlanesControls(visual_ids, title=spec.title, **data)


def _aabb(spec, visual_ids, controller):
    from cellier.gui.terminal.visuals import TerminalAABBWidget

    return TerminalAABBWidget(
        visual_ids,
        initial_enabled=spec.values["initial_enabled"],
        initial_line_width=spec.values["initial_line_width"],
        initial_color=spec.values["initial_color"],
        title=spec.title,
    )


def _trail(spec, visual_ids, controller):
    from cellier.gui.terminal.visuals import TerminalTrailControls

    return TerminalTrailControls(
        visual_ids, spec.values["axes"], spec.values["trail"], title=spec.title
    )


def _visual_outline(spec, visual_ids, controller):
    from cellier.gui.terminal.render import TerminalVisualOutlineControls

    return TerminalVisualOutlineControls(
        visual_ids, spec.values, palette=spec.values.get("palette", ())
    )


def _labels_outline(spec, visual_ids, controller):
    from cellier.gui.terminal.render import TerminalLabelsOutlineControls

    return TerminalLabelsOutlineControls(
        visual_ids, spec.values, palette=spec.values.get("palette", ())
    )


def _visual_occlusion(spec, visual_ids, controller):
    from cellier.gui.terminal.render import TerminalVisualOcclusionControls

    return TerminalVisualOcclusionControls(visual_ids, spec.values)


def _visual_picking(spec, visual_ids, controller):
    from cellier.gui.terminal.render import TerminalVisualPickingControls

    return TerminalVisualPickingControls(visual_ids, spec.values)


TERMINAL_BUILDERS = {
    "image": _image,
    "multiscale_gaussian_splat": _gaussian_splat,
    "level_of_detail": _level_of_detail,
    "loading": _loading,
    "loading_config": _loading_config,
    "lod_config": _lod_config,
    "mesh_section": _mesh_section,
    "trail": _trail,
    "aabb": _aabb,
    "clipping_planes": _clipping_planes,
    "render_planes": _render_planes,
    "visual_outline": _visual_outline,
    "labels_outline": _labels_outline,
    "visual_occlusion": _visual_occlusion,
    "visual_picking": _visual_picking,
    "dataset_info": _dataset_info,
}
"""``ControlSpec.kind`` -> terminal widget constructor."""
