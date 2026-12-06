# The scene file (.akrs), version 1

Little-endian. `"AKRS"`, `uint32 version = 1`, `uint32 xmlLength`, the XML (UTF-8), zero bytes up
to a multiple of 16 from the file's start, then the binary data. Units are metres, Z up.

```xml
<akar-render version="1">
  <film width="1920" height="1064" filter_width="1.5"/>
  <camera eye="x y z" right="x y z" up="x y z" forward="x y z" fov_y="0.785" shift_y="0"
          clip_start="0.01" clip_end="10000" ortho="0" ortho_half_height="5"/>
  <world kind="sky|color" color="r g b" strength="1" sun_dir="x y z" turbidity="2.5"/>
  <sun dir="x y z (towards the sun)" strength="4" angle="0.0105" color="r g b"/>
  <texture path="textures/0.jpg" colorspace="srgb|data"/>
  <material name="…" color="r g b (linear)" alpha="1" roughness="0.6" metallic="0" ior="1.5"
            specular="0.5" transmission="0" texture="-1" cutout="0" tint="0" tint_color="r g b"
            roughness_map="-1" metallic_from_map="0" normal_map="-1" normal_strength="1"
            emission="r g b" emission_strength="0" emission_texture="0" emission_lights="1"
            glass="0"/>
  <mesh name="…" vertices="V" triangles="T" offset="byte offset into the data" materials="m0 m1 …"/>
  <object mesh="0" tfm="12 numbers: three rows of a 3 x 4 matrix"/>
  <light type="point|spot|area" position="x y z" dir="x y z" color="r g b" power="watts"
         radius="0.02" spot_angle="0.8" spot_smooth="0.3" size_u="0.3" size_v="0.3" ellipse="0"/>
</akar-render>
```

A mesh's data, in order: positions (V × 3 float32), normals (V × 3 float32), texture coordinates
(V × 2 float32), triangles (T × 3 int32), and each triangle's material (T × uint16, an index into
the mesh's `materials`).

`cutout="1"`: the texture's alpha is the surface's (times the material's `alpha`, from 1.0.7).

`emission_texture="1"` (from 1.0.11; Akar 0.22.4 writes it for a glowing material with a
picture: a TV screen, a sign): the light's colour is the `texture`'s, pixel by pixel (times
`emission_strength`), in place of `emission`. Older packs ignore it and glow `emission` (Akar
writes the material's own colour there).

`emission_lights="0"` (from 1.0.12; Akar 0.23.0 writes it for a glowing material whose "Also
lights the room" isn't ticked, and for a material lit because its name says it's a lamp): the
glow is a look, not a light. It's as bright as before to the camera, in mirrors and sharp
reflections (singular rays) and through glass (transmission rays), on a path that hasn't bounced
off anything matte; anything else sees it dark, so it throws no light on walls or floors, and it
isn't sampled as a light. (1.0.12 let every glossy ray see it; the faint sheen of a matte wall is
glossy, so a screen still lit the wall round it. From 1.0.13 a reflection with `roughness` under
0.05, a mirror's or glass's, is drawn perfectly sharp, so it shows the glow.) Absent or `"1"`
(older Akar, or the tick on): it lights the room, as before. Older packs ignore it and light the
room.

`emission_exposed="s"` (from 1.0.14; Akar 0.23.2 writes it for a glowing picture that glows like
a screen and only looks lit): the screen follows the render's exposure, as a photographer exposes
for a screen, so its picture shows by day or night: its light is `s` × the picture's white (the
light that the exposure the render is made with shows as white, before Akar's tone curve), times
its texture. It's left out while the model's brightness is measured. Older packs ignore it and use
`emission_strength`, the screen's brightness as before.

`glass="1"` (from 1.0.8; Akar 0.13.5 writes it for a plain colour that's see-through): the
see-through part (1 − `alpha`) is clear, tinted by `color` as much as the surface is glossy (the
tint of a pane: each face takes its square root, a pane being two faces), with
its own reflection on top (Fresnel, IOR 1 + `specular`: 0.5 is glass's 1.5, both faces taken as
air to glass, so a pane seen at a slant isn't black; sharp or soft by `roughness`); a matt one keeps a body of its colour (`alpha` × `roughness`). Transparent, not
refracting: sunlight comes through a window. `glass="2"` (from 1.0.8; Akar 0.13.5 writes it
when that material is photoreal: glasses, vases, bottles): the see-through part bends the light
(Cycles' Glass BSDF, tinted the same way, IOR 1 + `specular`, rough by `roughness`), and shadow
rays go straight through it, tinted, so light still comes through. Older packs ignore `glass` (the surface mixed with
nothing by `alpha`). `specular` is the reflectivity (0.5 = a dielectric's own; Akar 0.13.5 writes
each material's).

`water="1"` (Akar 0.17 writes it for water, with `water_shallow="r g b"`, `water_deep="r g b"`
(linear), `water_muddiness` (0 clear to 1 muddy) and `water_depth` (metres it looks deep where
nothing is under it)). Akar writes clear water as `glass="2"` (smooth, IOR 1.33: `specular`
0.33, its waves a `normal_map` on texture coordinates in its own tile) and muddy water as an
opaque surface of its colour. From 1.0.9 clear water also gets a volume that absorbs: most of
the light gone after 9 m (clear) to 0.12 m (muddy), most of all the colours its shallow colour has
least of, so a pool's floor deepens in colour with depth. Older packs ignore it.

The pictures akar-render writes (`preview.akri`, `final.akri`): `"AKRI"`, `int32 width, height,
samples, 0`, then width × height RGBA float32, linear, top row first.
