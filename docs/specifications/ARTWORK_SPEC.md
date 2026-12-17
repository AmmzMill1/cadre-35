# Artwork and composition

CADRE / 35 reveals artwork from the local Personal Artwork Library. Square captures select album covers. Portrait captures select movie and television posters. The clipped raw and displayed rectangle must agree on a supported family.

| Family | Width ÷ height | Library category |
|---|---:|---|
| Square | 0.85–1.15 inclusive | albums |
| Portrait | 0.55–0.80 inclusive | movies and television |

The importer accepts JPEG, PNG, and WebP. It records source and prepared hashes, checks exact duplicates, and writes a prepared copy while preserving the original. The renderer verifies image hashes and dimensions before decoding. A decoded LRU is limited to 24 entries and 128 MiB.

Candidate ranking uses closest aspect ratio with recent-history preferences. The image is contained in the locked capture area, preserving proportions and avoiding crop. A failed candidate attempts another image in the same family. The prior lock persists if preparation fails.

The public source carries catalog metadata for archived tests. Personal artwork, archived images, and indexed local artwork are excluded. Users supply content and are responsible for its use. [Setup and import](../../README.md#04--bring-your-artwork) · [Attribution](../../THIRD_PARTY_NOTICES.md)
