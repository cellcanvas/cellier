// Add splats up by blending (after splat_accumulate.wgsl): the mass in the
// fixed-point buffer, as there, and the other sums in 32-bit float targets.
//
// ``BlendTargets`` and ``blend_targets`` are written by _splats.py, with one
// target per slot: the colour times the weighted mass, and the weighted mass.

@fragment
fn fs_blend(in: Varyings) -> BlendTargets {
    let mass = mass_in_pixel(in);
    if (mass <= 0.0) {
        discard;
    }
    add(slot_index(in), mass);
    let weighted = mass * in.weight;
    return blend_targets(in.slot, vec4f(weighted * in.color, weighted));
}
