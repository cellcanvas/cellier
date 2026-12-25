// The mean colour and weight of a slot whose sums are all in the buffer.

fn shade_of(position: vec2f, slot: u32, mass: f32) -> Shade {
    var out = Shade(vec3f(1.0), 1.0);
    var k = slot * N_SUMS;
    var weighted = mass;
    if (WEIGHTED_BLEND) {
        k += 1u;
        weighted = sum(position, k);
        out.weight = weighted / mass;
    }
    if (PER_SPLAT_COLOR) {
        out.color = vec3f(
            sum(position, k + 1u), sum(position, k + 2u), sum(position, k + 3u)
        ) / weighted;
    }
    return out;
}
