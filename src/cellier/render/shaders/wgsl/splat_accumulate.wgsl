// Add splats to a fixed-point accumulation buffer (after splat_vertex.wgsl).
//
// A fragment adds the mass the splat puts in its pixel.  Two u32 per pixel and
// sum: the carry into the second comes from the old value atomicAdd returns,
// so the sum does not depend on the order of the fragments.

// Whether an accumulation pixel covers two canvas pixels on each axis.
override HALF_RESOLUTION: bool = false;
// The sums a slot holds in the buffer, in this order: the mass; with
// WEIGHTED_BLEND the mass times the weight of its depth; with PER_SPLAT_COLOR
// that (or the mass) times red, green and blue.
override WEIGHTED_BLEND: bool = false;
override PER_SPLAT_COLOR: bool = false;
override N_SUMS: u32 = 1u;

@group(0) @binding(1) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(2) var scene_depth: texture_depth_2d;

struct Varyings {
    @builtin(position) position: vec4f,
    @location(0) local: vec2f,
    @location(1) @interpolate(flat) amplitude: f32,
    @location(2) @interpolate(flat) slot: u32,
    @location(3) @interpolate(flat) color: vec3f,
    @location(4) @interpolate(flat) weight: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, in: Instance) -> Varyings {
    let f = footprint(vertex, in);
    var out: Varyings;
    out.position = f.position;
    out.local = f.local;
    out.amplitude = f.amplitude;
    out.slot = f.slot;
    out.color = f.color;
    out.weight = f.weight;
    return out;
}

// The farthest scene depth an accumulation pixel covers.  The farthest, so
// that at half resolution splats reach the edge of an object in front.
// Written out, with the resolution a pipeline constant: as a loop over a
// uniform this cost half as much again as the rest of the draw.
fn depth_behind(p: vec2u) -> f32 {
    if (!HALF_RESOLUTION) {
        return textureLoad(scene_depth, p, 0);
    }
    let a = p * 2u;
    let b = min(a + vec2u(1u), textureDimensions(scene_depth) - vec2u(1u));
    return max(
        max(
            textureLoad(scene_depth, a, 0),
            textureLoad(scene_depth, vec2u(b.x, a.y), 0),
        ),
        max(
            textureLoad(scene_depth, vec2u(a.x, b.y), 0),
            textureLoad(scene_depth, b, 0),
        ),
    );
}

fn add(i: u32, mass: f32) {
    let x = mass * u.fixed_scale + 0.5;
    let wraps = floor(x / 4294967296.0);
    let low = u32(x - wraps * 4294967296.0);
    var high = u32(wraps);
    if (low > 0u) {
        let old = atomicAdd(&acc[2u * i], low);
        if (old > 0xffffffffu - low) {
            high += 1u;
        }
    }
    if (high > 0u) {
        atomicAdd(&acc[2u * i + 1u], high);
    }
}

// What the splat adds to its pixel; 0 outside its footprint and behind the
// scene.  The hardware depth test would not stop a write to the buffer, so the
// scene's depth is compared here.
fn mass_in_pixel(in: Varyings) -> f32 {
    let r2 = dot(in.local, in.local);
    let t2 = u.cutoff * u.cutoff;
    if (r2 >= t2) {
        return 0.0;
    }
    let p = vec2u(in.position.xy);
    if (u.depth_test == 1u && in.position.z >= depth_behind(p)) {
        return 0.0;
    }
    return in.amplitude * (exp(-0.5 * r2) - exp(-0.5 * t2));
}

// The first sum of the splat's pixel and slot.
fn slot_index(in: Varyings) -> u32 {
    let p = vec2u(in.position.xy);
    return ((p.y * u.acc_width + p.x) * u.n_slots + in.slot) * N_SUMS;
}

// The target is a placeholder: a render pass must have one.
@fragment
fn fs_main(in: Varyings) -> @location(0) vec4f {
    let mass = mass_in_pixel(in);
    if (mass <= 0.0) {
        discard;
    }
    var i = slot_index(in);
    add(i, mass);
    var weighted = mass;
    if (WEIGHTED_BLEND) {
        weighted *= in.weight;
        i += 1u;
        add(i, weighted);
    }
    if (PER_SPLAT_COLOR) {
        add(i + 1u, weighted * in.color.r);
        add(i + 2u, weighted * in.color.g);
        add(i + 3u, weighted * in.color.b);
    }
    return vec4f(0.0);
}
