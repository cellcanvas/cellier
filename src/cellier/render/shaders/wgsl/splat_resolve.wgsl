// Map accumulated splat density to light and add it to the scene's colour.

struct Resolve {
    color: array<vec4f, 16>,   // per slot: linear rgb times opacity
    limits: array<vec4f, 16>,  // per slot: x the low limit, y 1 / (high - low)
    n_slots: u32,
    acc_width: u32,
    acc_height: u32,
    step: u32,                 // canvas pixels per accumulation pixel, per axis
    inv_scale: f32,            // localizations per buffer unit
};

@group(0) @binding(0) var<uniform> r: Resolve;
@group(0) @binding(1) var<storage, read> acc: array<u32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(p[i], 0.0, 1.0);
}

fn mass_at(p: vec2u, slot: u32) -> f32 {
    let i = 2u * ((p.y * r.acc_width + p.x) * r.n_slots + slot);
    return (f32(acc[i]) + 4294967296.0 * f32(acc[i + 1u])) * r.inv_scale;
}

// Bilinear between accumulation pixels; exact where there is one per pixel.
fn mass(position: vec2f, slot: u32) -> f32 {
    if (r.step == 1u) {
        return mass_at(vec2u(position), slot);
    }
    let last = vec2f(f32(r.acc_width) - 1.0, f32(r.acc_height) - 1.0);
    let q = clamp(position / f32(r.step) - 0.5, vec2f(0.0), last);
    let a = vec2u(q);
    let b = min(a + vec2u(1u), vec2u(last));
    let t = fract(q);
    return mix(
        mix(mass_at(a, slot), mass_at(vec2u(b.x, a.y), slot), t.x),
        mix(mass_at(vec2u(a.x, b.y), slot), mass_at(b, slot), t.x),
        t.y,
    );
}

// Blended "one, one" in colour: light is added.  The alpha is the light's, so
// that splats on a transparent target are not lost.
@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    var light = vec3f(0.0);
    for (var s = 0u; s < r.n_slots; s++) {
        let t = (mass(position.xy, s) - r.limits[s].x) * r.limits[s].y;
        light += r.color[s].rgb * clamp(t, 0.0, 1.0);
    }
    return vec4f(light, clamp(max(light.r, max(light.g, light.b)), 0.0, 1.0));
}
