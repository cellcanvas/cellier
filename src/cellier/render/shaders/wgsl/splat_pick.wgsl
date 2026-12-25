// List the splats that cover one pixel (after splat_vertex.wgsl).
//
// Drawn with a 1 x 1 scissor over the pixel.  A fragment appends its splat:
// instance, mass at the pixel (times the weight of its depth, if there is one,
// but without the view's own factor), depth and distance from its mean in sigmas.

struct Hits {
    count: atomic<u32>,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    rows: array<vec4f>,
};

@group(0) @binding(1) var<storage, read_write> hits: Hits;
@group(0) @binding(2) var scene_depth: texture_depth_2d;

struct Varyings {
    @builtin(position) position: vec4f,
    @location(0) local: vec2f,
    @location(1) @interpolate(flat) amplitude: f32,
    @location(2) @interpolate(flat) instance: u32,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
    in: Instance,
) -> Varyings {
    let f = footprint(vertex, in);
    var out: Varyings;
    out.position = f.position;
    out.local = f.local;
    out.amplitude = f.amplitude * f.weight / max(f.scale, 1e-30);
    out.instance = instance;
    return out;
}

@fragment
fn fs_main(in: Varyings) -> @location(0) vec4f {
    let r2 = dot(in.local, in.local);
    let t2 = u.cutoff * u.cutoff;
    if (r2 >= t2) {
        discard;
    }
    let p = vec2u(in.position.xy);
    if (u.depth_test == 1u && in.position.z >= textureLoad(scene_depth, p, 0)) {
        discard;
    }
    let mass = in.amplitude * (exp(-0.5 * r2) - exp(-0.5 * t2));
    let i = atomicAdd(&hits.count, 1u);
    if (i < arrayLength(&hits.rows)) {
        hits.rows[i] = vec4f(bitcast<f32>(in.instance), mass, in.position.z, sqrt(r2));
    }
    return vec4f(0.0);
}
