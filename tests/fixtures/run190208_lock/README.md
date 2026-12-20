# Run 190208 lock replay

The full-size JPEGs come from the December 20 B2 emulator archive. The case data preserves original PNG hashes, model replies, input viewports, and published world boxes.

- obs_0025 reports five generic keys inside the lock plate during full grounding. The photo shows an inserted key among the plate's fixed features.
- obs_0026 reports six generic keys during collectible recovery. The current detector places the recovery crop up to three pixels from the recorded viewport.
- obs_0107 shows the loose key with monograms. Step 125 acquired it from the logged "key with monograms" target.

The CPU tests replay the recorded responses against the screenshot geometry and preserve the grounded lock plate as a target for a held key.
At step 26 the game consumed the earlier key after an item-use tap inside the plate. Steps 27 through 38 tapped the detections labeled `key` and gained nothing.
