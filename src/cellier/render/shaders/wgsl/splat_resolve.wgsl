// Map accumulated splat density to light and add it to the scene's colour.

// As in splat_accumulate.wgsl.  ``shade_of`` comes from splat_resolve_atomic.wgsl
// or splat_resolve_blend.wgsl.
override WEIGHTED_BLEND: bool = false;
override PER_SPLAT_COLOR: bool = false;
override N_SUMS: u32 = 1u;

struct Resolve {
    color: array<vec4f, 16>,   // per slot: linear rgb, opacity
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

// What a slot shows at a pixel, besides its mass.
struct Shade {
    color: vec3f,  // the mean of its splats; white where they have none
    weight: f32,   // the mean of their depths' weights
};

// The accumulation pixels round a position, and how far it is between them.
struct Around {
    a: vec2u,
    b: vec2u,
    t: vec2f,
};

fn around(position: vec2f) -> Around {
    let last = vec2f(f32(r.acc_width) - 1.0, f32(r.acc_height) - 1.0);
    let q = clamp(position / f32(r.step) - 0.5, vec2f(0.0), last);
    let a = vec2u(q);
    return Around(a, min(a + vec2u(1u), vec2u(last)), fract(q));
}

fn sum_at(p: vec2u, k: u32) -> f32 {
    let i = 2u * ((p.y * r.acc_width + p.x) * r.n_slots * N_SUMS + k);
    return (f32(acc[i]) + 4294967296.0 * f32(acc[i + 1u])) * r.inv_scale;
}

// Bilinear between accumulation pixels; exact where there is one per pixel.
fn sum(position: vec2f, k: u32) -> f32 {
    if (r.step == 1u) {
        return sum_at(vec2u(position), k);
    }
    let n = around(position);
    return mix(
        mix(sum_at(n.a, k), sum_at(vec2u(n.b.x, n.a.y), k), n.t.x),
        mix(sum_at(vec2u(n.a.x, n.b.y), k), sum_at(n.b, k), n.t.x),
        n.t.y,
    );
}

// A light is blended "one, one" in colour: it is added.  A cover, premultiplied,
// is blended "one, one minus alpha".
@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    var light = vec3f(0.0);
    var thickness = 0.0;
    var share = 0.0;
    for (var s = 0u; s < r.n_slots; s++) {
        let mass = sum(position.xy, s * N_SUMS);
        let t = (mass - r.limits[s].x) * r.limits[s].y;
        var color = r.color[s].rgb;
        var weight = 1.0;
        if (PER_SPLAT_COLOR || WEIGHTED_BLEND) {
            // With a low limit under 0 an empty pixel has t above 0, but no
            // mean colour or weight.
            if (mass <= 0.0) {
                continue;
            }
            let shade = shade_of(position.xy, s, mass);
            color *= shade.color;
            weight = shade.weight;
        }
        if (WEIGHTED_BLEND) {
            let own = r.color[s].a * max(t, 0.0);
            thickness += own;
            share += own * weight;
            light += own * weight * color;
        } else {
            light += color * r.color[s].a * clamp(t, 0.0, 1.0);
        }
    }
    if (WEIGHTED_BLEND) {
        if (share <= 0.0) {
            return vec4f(0.0);
        }
        let cover = 1.0 - exp(-thickness);
        return vec4f(light / share * cover, cover);
    }
    // The alpha is the light's, so that splats on a transparent target are not
    // lost.
    return vec4f(light, clamp(max(light.r, max(light.g, light.b)), 0.0, 1.0));
}
