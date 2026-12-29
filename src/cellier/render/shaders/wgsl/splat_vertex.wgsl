// Place Gaussian splats on the screen: one instanced quad per localization,
// the footprint of its covariance (EWA), widened to at least floor_px pixels.
//
// Instances are in the data frame: the axes of the data, relative to a fixed
// origin.  ``clip_from_data`` may flatten one of them (a 2D view).
//
// The accumulation and the pick draw share this file, so a pick lists exactly
// what was drawn.

struct Splat {
    clip_from_data: mat4x4f,
    extra_variance: vec4f,     // xyz, added to the diagonal, data units^2;
                               // w the depth weight, 0 for none
    viewport: vec2f,           // the canvas in accumulation pixels
    floor_px2: f32,
    cutoff: f32,               // in sigmas
    kernel_norm: f32,
    fixed_scale: f32,          // buffer units per localization
    density_ref: f32,          // > 0: scale mass to this depth's pixel area
    depth_falloff: f32,
    n_slots: u32,
    acc_width: u32,
    depth_test: u32,
    color_mode: u32,           // 0 uniform, 1 per splat
    slot_of: array<vec4u, 16>, // channel -> slot, HIDDEN for a hidden channel
    slab: vec4f,               // xyz the normal; w 1 in a slab, else 0
    slab_range: vec4f,         // dot(normal, p) kept between x and y;
                               // z where depth weights start, w 1 / their range
    clips: array<vec4f, 16>,   // kept where dot(xyz, p) >= w
    region_center: vec4f,      // the highlight's shape
    region_half: vec4f,        // a sphere: its radius on each axis
    n_clips: u32,
    region_mode: u32,          // 0 off, 1 to the highlight slot, 2 keep inside
    region_kind: u32,          // 0 sphere, 1 box
    region_slot: u32,
};

const HIDDEN: u32 = 0xffffffffu;
const MAX_CHANNELS: u32 = 64u;
const TWO_PI: f32 = 6.283185307179586;
const SQRT1_2: f32 = 0.7071067811865476;
const INV_SQRT_TWO_PI: f32 = 0.3989422804014327;

@group(0) @binding(0) var<uniform> u: Splat;

struct Instance {
    @location(0) position: vec3f,
    @location(1) weight: f32,
    @location(2) cov_a: vec4f,  // xx, xy, xz, yy
    @location(3) cov_b: vec2f,  // yz, zz
    @location(4) color: vec4f,  // sRGB, alpha
    @location(5) channel: u32,
};

struct Footprint {
    position: vec4f,
    local: vec2f,
    amplitude: f32,  // peak mass per pixel, for the kernel cut at the cutoff
    scale: f32,      // what the view's depth multiplied the mass by
    slot: u32,
    color: vec3f,    // linear rgb; white unless coloured per splat
    weight: f32,     // by depth: 1 for the farthest, and without a depth weight
};

fn culled() -> Footprint {
    var out: Footprint;
    out.position = vec4f(-2.0, -2.0, 0.5, 1.0);
    return out;
}

fn linear_from_srgb(c: vec3f) -> vec3f {
    return select(
        pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)
    );
}

// Near splats weigh more.  Never under 1, so that the share of a far splat is
// not rounded away in the fixed-point sums; the common factor cancels.
fn weight_of_depth(clip: vec4f, ndc_z: f32) -> f32 {
    let depth = select(ndc_z, clip.w, u.density_ref > 0.0);
    let d = clamp((depth - u.slab_range.z) * u.slab_range.w, 0.0, 1.0);
    return exp(u.extra_variance.w * (1.0 - d));
}

// erfc for x >= 0 (Abramowitz and Stegun 7.1.26, absolute error < 1.5e-7).
fn erfc_positive(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
        + t * (-1.453152027 + t * 1.061405429))));
    return poly * exp(-x * x);
}

// The share of a standard normal above x.
fn upper_tail(x: f32) -> f32 {
    if (x >= 0.0) {
        return 0.5 * erfc_positive(x * SQRT1_2);
    }
    return 1.0 - 0.5 * erfc_positive(-x * SQRT1_2);
}

fn normal_pdf(x: f32) -> f32 {
    return INV_SQRT_TWO_PI * exp(-0.5 * x * x);
}

// x times the normal's density at x; 0 where x stands for no bound.
fn times_pdf(x: f32) -> f32 {
    if (abs(x) > 40.0) {
        return 0.0;
    }
    return x * normal_pdf(x);
}

fn inside_region(position: vec3f) -> bool {
    let d = (position - u.region_center.xyz) / u.region_half.xyz;
    if (u.region_kind == 0u) {
        return dot(d, d) <= 1.0;
    }
    return all(abs(d) <= vec3f(1.0));
}

// Whether a ball of data radius ``radius`` around the point with clip
// coordinates ``clip`` lies wholly outside a side plane of the frustum.  The
// footprint below is linearised at the centre: a splat far off to the side,
// just in front of the camera, would otherwise get a quad over the screen.
fn outside_frustum(m: mat4x4f, clip: vec4f, radius: f32) -> bool {
    let r0 = vec3f(m[0][0], m[1][0], m[2][0]);
    let r1 = vec3f(m[0][1], m[1][1], m[2][1]);
    let r3 = vec3f(m[0][3], m[1][3], m[2][3]);
    return (clip.w - clip.x) < -radius * length(r3 - r0)
        || (clip.w + clip.x) < -radius * length(r3 + r0)
        || (clip.w - clip.y) < -radius * length(r3 - r1)
        || (clip.w + clip.y) < -radius * length(r3 + r1);
}

fn footprint(vertex: u32, in: Instance) -> Footprint {
    // A splat with no weight adds no light: drop it before it covers a pixel.
    // A source that switches splats off by weight then costs no fill.
    if (in.channel >= MAX_CHANNELS || !(in.weight > 0.0)) {
        return culled();
    }
    let per_splat = u.color_mode == 1u;
    // Before the highlight: a splat switched off by its alpha stays off in it.
    if (per_splat && in.color.a <= 0.0) {
        return culled();
    }
    var slot = u.slot_of[in.channel / 4u][in.channel % 4u];
    if (slot == HIDDEN) {
        return culled();
    }
    var highlighted = false;
    if (u.region_mode != 0u) {
        let inside = inside_region(in.position);
        if (u.region_mode == 2u && !inside) {
            return culled();
        }
        if (u.region_mode == 1u && inside) {
            slot = u.region_slot;
            highlighted = true;
        }
    }
    var cov = mat3x3f(
        vec3f(in.cov_a.x + u.extra_variance.x, in.cov_a.y, in.cov_a.z),
        vec3f(in.cov_a.y, in.cov_a.w + u.extra_variance.y, in.cov_b.x),
        vec3f(in.cov_a.z, in.cov_b.x, in.cov_b.y + u.extra_variance.z),
    );
    var position = in.position;
    var mass = in.weight;
    var color = vec3f(1.0);
    if (per_splat && !highlighted) {
        mass *= in.color.a;
        color = linear_from_srgb(in.color.rgb);
    }
    // A plane keeps the share of the splat on its side.
    for (var i = 0u; i < u.n_clips; i++) {
        let n = u.clips[i].xyz;
        let s = sqrt(max(dot(n, cov * n), 1e-30));
        let share = upper_tail((u.clips[i].w - dot(n, position)) / s);
        if (share < 1e-6) {
            return culled();
        }
        mass *= share;
    }
    if (u.slab.w > 0.0) {
        // The share inside, and the mean and covariance of that share: a
        // truncated normal along the slab's normal, regressed onto the rest.
        let n = u.slab.xyz;
        let cn = cov * n;
        let s2 = max(dot(n, cn), 1e-30);
        let s = sqrt(s2);
        let at = dot(n, position);
        let a = (u.slab_range.x - at) / s;
        let b = (u.slab_range.y - at) / s;
        var share: f32;
        if (b < 0.0) {
            share = upper_tail(-b) - upper_tail(-a);
        } else {
            share = upper_tail(a) - upper_tail(b);
        }
        if (share < 1e-6) {
            return culled();
        }
        mass *= share;
        let r = (normal_pdf(a) - normal_pdf(b)) / share;
        let shift = clamp(s * r, u.slab_range.x - at, u.slab_range.y - at);
        let kept = clamp(
            1.0 + (times_pdf(a) - times_pdf(b)) / share - r * r, 0.0, 1.0
        );
        let k = cn / s2;
        position += k * shift;
        let change = s2 * (kept - 1.0);
        cov = mat3x3f(
            cov[0] + k * (k.x * change),
            cov[1] + k * (k.y * change),
            cov[2] + k * (k.z * change),
        );
    }
    let m = u.clip_from_data;
    let clip = m * vec4f(position, 1.0);
    if (clip.w <= 0.0) {
        return culled();
    }
    let ndc = clip.xyz / clip.w;
    if (ndc.z < 0.0 || ndc.z > 1.0) {
        return culled();
    }
    let radius = u.cutoff * sqrt(max(cov[0][0] + cov[1][1] + cov[2][2], 0.0));
    if (outside_frustum(m, clip, radius)) {
        return culled();
    }
    var scale = 1.0;
    if (u.density_ref > 0.0) {
        // A pixel covers an area that grows with the depth squared.  Scaled
        // so, a pixel holds localizations per area, whatever its depth.
        let f = u.density_ref / clip.w;
        scale = f * f * pow(f, u.depth_falloff);
    }

    // The Jacobian of data -> pixels at the centre: exact for an
    // orthographic camera, the local linearisation under perspective.
    let r0 = vec3f(m[0][0], m[1][0], m[2][0]);
    let r1 = vec3f(m[0][1], m[1][1], m[2][1]);
    let r3 = vec3f(m[0][3], m[1][3], m[2][3]);
    let half_viewport = 0.5 * u.viewport;
    let iw2 = 1.0 / (clip.w * clip.w);
    let jx = (r0 * clip.w - clip.x * r3) * (iw2 * half_viewport.x);
    let jy = (r1 * clip.w - clip.y * r3) * (iw2 * half_viewport.y);
    // The kernel is normalised, so the floor widens a splat and keeps its mass.
    let sxx = dot(jx, cov * jx) + u.floor_px2;
    let syy = dot(jy, cov * jy) + u.floor_px2;
    let sxy = dot(jx, cov * jy);
    let mid = 0.5 * (sxx + syy);
    let det = sxx * syy - sxy * sxy;
    let disc = sqrt(max(mid * mid - det, 0.0));
    let l1 = mid + disc;
    let l2 = max(mid - disc, 1e-8);
    var e1: vec2f;
    if (abs(sxy) > 1e-12 * mid) {
        e1 = normalize(vec2f(l1 - syy, sxy));
    } else if (sxx >= syy) {
        e1 = vec2f(1.0, 0.0);
    } else {
        e1 = vec2f(0.0, 1.0);
    }
    let e2 = vec2f(-e1.y, e1.x);
    var corners = array<vec2f, 4>(
        vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0)
    );
    let corner = corners[vertex] * u.cutoff;
    let offset = e1 * (corner.x * sqrt(l1)) + e2 * (corner.y * sqrt(l2));

    var out: Footprint;
    out.position = vec4f(ndc.xy + offset / half_viewport, ndc.z, 1.0);
    out.local = corner;
    out.amplitude = mass * scale * u.kernel_norm / (TWO_PI * sqrt(l1 * l2));
    out.scale = scale;
    out.slot = slot;
    out.color = color;
    out.weight = weight_of_depth(clip, ndc.z);
    return out;
}
