//! Which sky each region of the mouth network shows, and where it lives on the GPU.
//!
//! Region r shows skybox (current + r) mod n. Regions 0 and 1 use the near and far sky
//! buffers every wormhole view already uploads; any other distinct sky is packed once
//! into a contiguous pixel buffer at a validated pixel offset. Storage therefore grows
//! with the number of distinct skies (at most the n loaded), never with mouth count.

use black_hole::wormhole::network::shared::MAX_REGIONS;

/// Table entry source: the near sky buffer.
pub const NEAR: u32 = 0;
/// Table entry source: the far sky buffer.
pub const FAR: u32 = 1;
/// Table entry source: the packed buffer at the entry's pixel offset.
pub const PACKED: u32 = 2;
/// Flag: this region repeats a sky an earlier region shows, so it is tinted.
pub const REPEAT: u32 = 4;
/// Flag: this region's sky has not loaded; the near sky is shown tinted instead.
pub const FALLBACK: u32 = 8;

/// Per region `[source | flags, pixel offset, width, height]`, and the skybox indices
/// packed in order with their total pixel count.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SkyLayout {
    pub entries: [[u32; 4]; MAX_REGIONS],
    pub packed: Vec<usize>,
    pub pixels: usize,
}

/// Lay out the skies of `regions` regions from `sizes[i]`, the (width, height) of
/// skybox i or None while it loads, with skybox `current` in region 0. Refuses sizes
/// whose pixel counts, offsets or byte total overflow, so the kernel never reads
/// outside the buffer.
pub fn sky_layout(
    regions: usize,
    current: usize,
    sizes: &[Option<(u32, u32)>],
) -> Result<SkyLayout, &'static str> {
    let n = sizes.len();
    if n == 0 || regions == 0 || regions > MAX_REGIONS {
        return Err("no skyboxes or an invalid region count");
    }
    let mut layout = SkyLayout::default();
    let mut offsets = Vec::new();
    for r in 0..regions {
        let sky = (current + r) % n;
        let repeat = if r >= n { REPEAT } else { 0 };
        layout.entries[r] = if sky == current % n {
            [NEAR | repeat, 0, 0, 0]
        } else if sky == (current + 1) % n {
            [FAR | repeat, 0, 0, 0]
        } else if let Some((w, h)) = sizes[sky].filter(|&(w, h)| w > 0 && h > 0) {
            let offset = match layout.packed.iter().position(|&p| p == sky) {
                Some(slot) => offsets[slot],
                None => {
                    let offset = layout.pixels;
                    let size = (w as usize)
                        .checked_mul(h as usize)
                        .ok_or("sky size overflows")?;
                    layout.pixels = offset.checked_add(size).ok_or("packed skies overflow")?;
                    layout.packed.push(sky);
                    offsets.push(offset);
                    offset
                }
            };
            [
                PACKED | repeat,
                u32::try_from(offset).map_err(|_| "sky offset exceeds u32")?,
                w,
                h,
            ]
        } else {
            [NEAR | FALLBACK, 0, 0, 0]
        };
    }
    layout
        .pixels
        .checked_mul(16)
        .ok_or("packed sky bytes overflow")?;
    Ok(layout)
}

/// `entries` with every packed entry whose pixels do not lie inside a buffer of
/// `pixels` pixels turned into a fallback, so the kernel never reads out of bounds.
pub fn within(mut entries: [[u32; 4]; MAX_REGIONS], pixels: usize) -> [[u32; 4]; MAX_REGIONS] {
    for e in &mut entries {
        let end = (e[2] as usize)
            .checked_mul(e[3] as usize)
            .and_then(|n| n.checked_add(e[1] as usize));
        if e[0] & 3 == PACKED && !end.is_some_and(|end| end <= pixels) {
            *e = [NEAR | FALLBACK, 0, 0, 0];
        }
    }
    entries
}

/// One status line per region naming its sky, so the outcome view's region colours
/// and the skies can be matched.
pub fn sky_labels(layout: &SkyLayout, regions: usize, current: usize, names: &[&str]) -> String {
    (0..regions)
        .map(|r| {
            let sky = (current + r) % names.len();
            let flags = layout.entries[r][0];
            if flags & FALLBACK != 0 {
                format!(
                    "region {r}: {} loading, showing {} tinted",
                    names[sky],
                    names[current % names.len()]
                )
            } else if flags & REPEAT != 0 {
                format!("region {r}: {} (repeated, tinted)", names[sky])
            } else {
                format!("region {r}: {}", names[sky])
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOADED: [Option<(u32, u32)>; 4] =
        [Some((8, 4)), Some((16, 8)), Some((32, 16)), Some((4, 2))];

    #[test]
    fn regions_take_successive_skies_and_pack_only_the_extra_ones() {
        let layout = sky_layout(4, 1, &LOADED).unwrap();
        assert_eq!(layout.entries[0], [NEAR, 0, 0, 0]);
        assert_eq!(layout.entries[1], [FAR, 0, 0, 0]);
        assert_eq!(layout.entries[2], [PACKED, 0, 4, 2]);
        assert_eq!(layout.entries[3], [PACKED, 8, 8, 4]);
        assert_eq!((layout.packed.clone(), layout.pixels), (vec![3, 0], 8 + 32));
        assert_eq!(&layout.entries[4..], &[[0; 4]; 4]);
    }

    #[test]
    fn more_regions_than_skies_repeat_them_tinted() {
        let layout = sky_layout(6, 0, &LOADED).unwrap();
        assert_eq!(layout.entries[4], [NEAR | REPEAT, 0, 0, 0]);
        assert_eq!(layout.entries[5], [FAR | REPEAT, 0, 0, 0]);
        assert_eq!(layout.entries[2], [PACKED, 0, 32, 16]);
        assert_eq!(layout.entries[3], [PACKED, 512, 4, 2]);
        assert_eq!(layout.packed, vec![2, 3]);
        let labels = sky_labels(&layout, 6, 0, &["a", "b", "c", "d"]);
        assert!(
            labels.contains("region 2: c,") && labels.contains("region 4: a (repeated, tinted)")
        );
    }

    #[test]
    fn a_sky_still_loading_falls_back_and_says_so() {
        let sizes = [Some((8, 4)), Some((8, 4)), None];
        let layout = sky_layout(3, 0, &sizes).unwrap();
        assert_eq!(layout.entries[2], [NEAR | FALLBACK, 0, 0, 0]);
        assert!(layout.packed.is_empty());
        assert!(
            sky_labels(&layout, 3, 0, &["a", "b", "c"])
                .contains("region 2: c loading, showing a tinted")
        );
    }

    #[test]
    fn entries_outside_the_uploaded_buffer_fall_back() {
        let layout = sky_layout(4, 1, &LOADED).unwrap();
        assert_eq!(within(layout.entries, layout.pixels), layout.entries);
        let short = within(layout.entries, layout.pixels - 1);
        assert_eq!(short[3], [NEAR | FALLBACK, 0, 0, 0]);
        assert_eq!(short[2], layout.entries[2]);
        assert_eq!(within(layout.entries, 0)[2], [NEAR | FALLBACK, 0, 0, 0]);
    }

    #[test]
    fn offsets_past_u32_are_refused() {
        let big = Some((65_536, 65_536));
        assert_eq!(
            sky_layout(4, 0, &[Some((1, 1)), Some((1, 1)), big, big]),
            Err("sky offset exceeds u32")
        );
        assert!(sky_layout(0, 0, &LOADED).is_err());
        assert!(sky_layout(MAX_REGIONS + 1, 0, &LOADED).is_err());
        assert!(sky_layout(1, 0, &[]).is_err());
    }
}
