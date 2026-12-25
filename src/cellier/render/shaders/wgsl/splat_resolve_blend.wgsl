// The mean colour and weight of a slot whose sums were blended into a float
// texture, a layer per slot: the colour times the weighted mass, and that mass.

@group(0) @binding(2) var layers: texture_2d_array<f32>;

fn shade_of(position: vec2f, slot: u32, mass: f32) -> Shade {
    var c: vec4f;
    if (r.step == 1u) {
        c = textureLoad(layers, vec2u(position), slot, 0);
    } else {
        let n = around(position);
        c = mix(
            mix(textureLoad(layers, n.a, slot, 0),
                textureLoad(layers, vec2u(n.b.x, n.a.y), slot, 0), n.t.x),
            mix(textureLoad(layers, vec2u(n.a.x, n.b.y), slot, 0),
                textureLoad(layers, n.b, slot, 0), n.t.x),
            n.t.y,
        );
    }
    return Shade(c.rgb / max(c.a, 1e-30), c.a / mass);
}
