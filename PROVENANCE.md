# Provenance

- crates.io packages: `gpui-pre`, `gpui-pre-apple`, `gpui-pre-macos`, `gpui-pre-wgpu`, and `gpui-pre-windows` 0.3.4
- declared upstream repository: https://github.com/zed-industries/zed
- Zed snapshot recorded by the crates: `69164008341295ad481bb11c0334a712ca8c23e3`
- local deltas:
  - `patches/gpui-pre-macos-embedded-runloop.patch`
  - `crates/gpui-pre/src/scene.rs`, `crates/gpui-pre/src/bounds_tree.rs`
  - 2D paint transforms across `crates/gpui-pre`, `crates/gpui-pre-apple`, `crates/gpui-pre-wgpu`, and `crates/gpui-pre-windows`
  - CSS box shadow geometry in `crates/gpui-pre` and the three shader files
  - Multi-stop linear gradients with unchanged GPU record sizes, and CSS outlines, in
    `crates/gpui-pre` and the three shader files

The macOS patch touches only `src/platform.rs`. It adds an embedded macOS event-loop mode so GPUI can run inside a host process (Retend's Node/napi binding) instead of taking over the process with a blocking `CFRunLoopRun()`.

The original `gpui-pre` performance patch has two parts:

- `src/scene.rs` replaces per-primitive bounds-tree insertion during `Scene::replay` with a single reserved order range for the whole cached fragment. This keeps cached paint replay linear in the number of primitives. Scene unit tests cover overlap ordering, layer ordering, active-layer inheritance, and clipped fragment extents.
- `src/bounds_tree.rs` replaces the unbalanced "nested internal" overflow behavior with a balanced linear-split R-tree. The upstream snapshot builds a caterpillar of depth O(n / MAX_CHILDREN) under monotonic insertion (long lists, stacked rows), making ordering look quadratic per frame. Splitting full nodes into siblings keeps the tree at O(log n) depth. Tests cover balance under column insertion and brute-force ordering equivalence.

The transform patch is renderer-wide. Core GPUI assigns transformed primitives a compact `SpatialId` that references shared affine/clip state, while identity primitives stay on the original rendering path without spatial uploads or shader transform work. Hit-testing and input coordinates are mapped back into element-local space, and sparse spatial/clip state is remapped through scene replay. `gpui-pre-apple`, `gpui-pre-wgpu`, and `gpui-pre-windows` use separate transformed pipelines while preserving the upstream GPU record sizes and shaders for identity batches. This keeps transforms in the paint path rather than forcing layout changes or attaching a full matrix to every primitive.

Apple, WGPU, and Windows are included here because that renderer contract changed. They are sibling crates from the same `gpui-pre` 0.3.4 / Zed snapshot, not unrelated third-party dependencies, and must move in lockstep with the patched core crate.

The Windows implementation targets Direct3D 11 (`vs_4_1`/`ps_4_1` so 10.1-level hardware stays supported). Instance records keep their upstream strides with the CPU-only draw order replaced by the spatial id; spatial states and ancestor clips upload to `t2`/`t3` and transformed draws select `*_transformed` shader entry points. Paths are baked on the CPU into the screen-space intermediate texture instead of growing new path shaders.

The box shadow patch makes shadows follow CSS: they line up with the element's snapped edges, corners follow the spread, drop shadows are clipped out of an element that would let them show through, and inset shadows start inside the border. `Shadow::mode` (`ShadowMode`) replaces `Shadow::inset` and selects the clipping in the Metal, WGSL, and HLSL shaders. Elements with an opaque background keep the unclipped path, which avoids a light seam along antialiased corners. Scene culling and ordering use the area a shadow really covers, including its blur.

The gradient patch lets a linear gradient hold up to four color stops, each with its own
percentage. `Background` keeps an ordinary four-stop array on the CPU, and `GpuBackground`
packs it into the 72 bytes upstream records used, so the GPU records keep their sizes and
strides in the Metal, WGSL (including the WebGL texture transport), and HLSL layouts: a quad
stays at 160 bytes and a path rasterization vertex at 104. The first two stops ride where they
always did. A gradient leaves the `solid` color slot unused, so the third and fourth stops
share those 16 bytes as packed words (an RGBA8 color, then the position's float bits), and the
old alignment padding holds the stop count. The slot is typed as words rather than floats
because loading packed integers as floats can produce signaling NaN patterns a GPU may alter;
solid, pattern, and checkerboard backgrounds keep their color in the same words as float bits,
which the shaders read back with `bitcast` or `asfloat`. `linear_gradient` keeps its signature
and its two-stop output, and still draws a reversed smooth gradient when its first stop sits
past its second. `linear_gradient_stops` takes a slice, since a CSS gradient arrives with a
running stop count, and moves a stop that sits before an earlier one up to that position as CSS
does. The vertex stage still converts only the first two stops and hands those to the fragment
stage, so solid quads gain nothing and two-stop gradients keep their cost; the stops past the
second are unpacked in the fragment stage only when a pixel blends across them, and the Windows
transformed quad carries the packed words and the stop count in two flat outputs instead of
reloading the record. Stops mix with their alpha multiplied in, as CSS does, so a fade to or
through a transparent stop keeps the visible stops' colors. The gradient line has the CSS
length, `|width * sin(angle)| + |height * cos(angle)|`, so diagonal gradients on boxes that are
not square match CSS too.
A stop position equal to another makes a hard edge rather than dividing by zero, with the later
stop winning at that exact position.

The mask patch adds CSS `mask-image` with linear gradients. `Style::mask_image` and
`Styled::mask_image` take a linear gradient whose alpha fades the element and everything inside it
as one picture. `Scene` keeps each mask group as its own primitive list with its own ordering tree
and layer stack, so primitives outside a group cannot sort in between; the group itself is one
primitive of the surrounding scene, with bounds, content mask, gradient, spatial id and order, and
groups nest. `Scene::paint_operations` stays one flat list with start and end markers, so `replay`
of cached ranges re-maps group spatial state and replays primitives in their recorded order
without changing scenes that have no masks. Empty or fully clipped groups are dropped. Deferred draws painted after
the main tree are outside any group, like the browser's top layer, and text inside a group falls
back from LCD antialiasing to grayscale. With a 2D transform the group is drawn once and the
gradient is evaluated in the element's own border-box coordinates. The Metal, WGSL (storage and
WebGL) and HLSL renderers draw a group into a reused offscreen texture per nesting depth (created
on first use and released on resize or device loss), then composite one premultiplied quad that
samples that texture and multiplies by the gradient's alpha. Existing pipelines now accumulate the
alpha channel with `OneMinusSourceAlpha` so offscreen pictures are correctly premultiplied; on
opaque windows RGB output is unchanged. Mask records add a 112-byte GPU record, while scenes
without masks keep the existing record sizes and fast paths.

The outline patch adds `outline_width`, `outline_color`, and `outline_offset` to `Style` and
the `Styled` trait, following CSS `outline`, `outline-color`, and `outline-offset`.
`Window::paint_outline` paints a ring that takes no layout space, measured from the element's
snapped bounds with device-pixel stroke widths. Its inner edge follows the element's rounded
corners through the `spread_corner_radii` rule that shadows now share, and the ring's width
carries on outside that, clamped to half the ring's shortest side; a negative offset moves the
ring inside the element but stops where each outer side would drop below twice the ring's
width, as CSS requires. Rounded corners shrink with that offset and square ones stay square. The ring paints above the element's background, border, and children,
with its own color at zero alpha behind it so the antialiased inner edge does not darken, and
the element's own `overflow` does not clip it, while ancestor clipping, element opacity, and
2D transforms apply as they do to any other quad.

`KeystrokeEvent` reports `is_held`, so that keystroke interceptors and observers can tell an
automatic repeat from a new press.

`App::active_drag_value` gives listeners the value being dragged, such as files from another
application.

A focused element without a role reports its nearest ancestor that has one to screen readers,
instead of the whole window. This covers a text field whose role is on its outer element.
`img` and `svg` elements pass their role and `aria_*` properties on to screen readers too.
`Window::simulate_a11y_activation` lets tests build the accessibility tree.

To refresh against a newer snapshot:

1. Extract matching `gpui-pre`, `gpui-pre-apple`, `gpui-pre-macos`, `gpui-pre-wgpu`, and `gpui-pre-windows` crates from crates.io onto a clean branch.
2. Re-apply the embedded macOS run-loop patch and rebase the core/renderer transform and performance changes.
3. Keep all five Cargo package versions aligned with the snapshot being replaced.
4. Point `retend-gpui` at the new commit and bump every patched `gpui-pre*` pin together.
