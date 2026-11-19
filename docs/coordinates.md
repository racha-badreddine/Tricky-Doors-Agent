# Screenshot coordinates

Observation hotspot boxes, inventory tap points, Action.xy/xy2 and
puzzle_state.cell_xy are integer pixels in the **full current screenshot**,
with the origin at the upper left. Tap coordinates run from zero through
width - 1 and height - 1. Box right and bottom edges are exclusive, so a
full-frame box may end at width and height. Executor receives these pixels
as before; do not pass normalized coordinates to these interfaces.

Use ScreenGeometry from tricky_doors.core.geometry when reusing a position
between frames or when converting viewport-relative detections. The viewport
is an optional box in full screenshot pixels. Supply a measured box for
asymmetric bars, cutouts or crops. ScreenGeometry.letterboxed(size,
content_size) computes a centered fit when the game's reference aspect ratio
is known. It does not detect bars or handle layout reflow across phones.

Example: transfer a reference box to a 2400 x 1080 frame where 16:9 content is
centered (a 1920 x 1080 viewport starting at x=240).

    source = ScreenGeometry((1600, 900))
    destination = ScreenGeometry.letterboxed((2400, 1080), (16, 9))
    bbox = destination.denormalize_bbox(source.normalize_bbox((400, 225, 800, 450)))

Use continuous viewport edges as the common scale. A pixel at coordinate
x is the half-open interval [x, x + 1) and has center x + 0.5. A point
normalizes its center; a box normalizes its edges. The destination tap is
the pixel containing the scaled center (an exact boundary selects the
right/bottom pixel). An explicit normalized endpoint of 1 selects the last
pixel. Boxes round outward, so a tap derived from a source pixel inside a
box remains inside the transformed box. Downscaling can map several source
pixels to one destination pixel and make small boxes overlap. Cross-size
round trips cannot recover the discarded detail. Rounding box edges outward
can also grow a box when it is transferred back.

Points or boxes outside the supplied viewport are rejected. Use full-frame
geometry for controls outside the game viewport. The simulator's legacy
scenario hit test still includes the right and bottom box edges.

VisionPerceiver validates coordinates against dimensions read from the original
frame. Unknown frame types are checked for valid nonnegative geometry without
inventing upper bounds. Missing or unreadable frame paths return no dimensions.
PNG dimensions require a complete chunk stream with valid checksums. This
check does not decompress or validate the pixel stream. Replay reports the
current frame dimensions. An empty replay returns None from screenshot() and
raises ValueError from size().

Executor captures a fresh frame before TAP, SWIPE or USE_ITEM. It rejects an
unknown size, a size that disagrees with the observation, or an invalid
coordinate before sending input. USE_ITEM checks both points before the
first tap. A new frame size invalidates the remaining proposal, which the
agent replans. The executor never uses the nominal Android wm size. That
size remains available from AdbDevice.size() before the first capture for
compatibility. After a broken capture, a new valid capture is required.

ADB input is expected to match screenshot orientation, origin and scale.
Verify this on both phones before reusing coordinates for live actions.
A size check alone cannot detect same-size rotations or changes after
capture, including between the two taps of USE_ITEM.
