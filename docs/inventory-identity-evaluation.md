# World 01 inventory identity evaluation

The evaluation runs the existing HUD detector on the original fixtures. It associates a clear annotation with a detected slot by slot index and IoU ≥ 0.50. Only evaluation bookkeeping uses slot index. Both recognizers receive the same RGB slot crops and choose an opaque enrolled ID by image similarity.

## Frozen protocol

The three original development views are the microwave keypad, the closed-fridge kitchen overview and the aquarium with three chips. The five enrollment screens below supply one crop per listed identity. Enrollment and development images are excluded from the 42-image evaluation. Each enrolled ID is assigned in the listed order, independently of the slot index. Evaluation annotations are used after inference for scoring. These are distinct screenshots from one fixture archive, with no independent-visit or device identifiers.

| Enrollment screenshot | Reference identities |
| --- | --- |
| `kitchen/microwave/door_closed.jpg` | Bottle, match, paper |
| `kitchen/microwave/door_open_turntable_visible.jpg` | Fuse, green gloves |
| `living_room/aquarium/key_in_inventory.jpg` | Key |
| `living_room/overview/lit_with_rope.jpg` | Colored-chip stack, chair leg, rope |
| `living_room/overview/four_chips_and_pry_tool.jpg` | Bent pry tool, chess piece |

- **RGB template** resizes aligned crops to 24 × 24 RGB and uses root mean square pixel distance divided by 255. The existing maximum distance is 0.12; the next identity must be at least 0.04 farther away.
- **Perceptual hash** resizes aligned crops to 32 × 32 luminance, projects onto the lowest 8 × 8 spatial frequencies and drops the DC component. The remaining 63 coefficients are thresholded at their median. Hamming distance is at most 10 bits, and the next identity must be at least 4 bits farther away. Both methods reject low contrast and ties.
- **Selection** uses development results only. Prefer the method with more correct assignments provided it adds neither wrong assignments nor acceptances in the leave-one-reference-out check. Perceptual hashing recognized 9/10 correctly versus 4/10 for RGB. Neither made a wrong assignment or accepted a development query with its own reference withheld (0/10 each). These methods, thresholds, and the enrollment list were fixed before evaluating the 42 images.

## Denominators

- **Same-item consistency** weights each annotated identity with at least two evaluated appearances once. All its appearances must return the same nonempty ID. The recognized-only version requires at least two recognized appearances and checks only those.
- **Different-item distinguishability** uses unordered pairs from different screenshots with distinct known annotated identities. The overall numerator requires both appearances recognized with different IDs. The recognized-only denominator includes only pairs where both have IDs.
- **False merges** are different-item pairs assigned the same ID, among recognized different-item pairs. **False splits** are same-item pairs assigned different IDs, among recognized cross-screen same-item pairs. **Cross-slot consistency** uses cross-screen same-item pairs at different slot indices, with both overall and recognized-only rates.
- **Coverage** counts known annotated appearances that receive an ID, including those with no enrolled reference in its denominator. Abstentions are its complement. **Correct identity** independently checks whether the ID equals the enrolled identity. For unknown annotations, the report counts acceptances without assigning a ground-truth identity. Missing slot detections count as unresolved annotations.
- The inventory gate is measured on every evaluation frame. A hidden strip, an unidentified detected slot, or a duplicate ID prevents publication under the current adapter policy. The counts isolate inventory from scene matching and model availability. All detected centers in this set were inside the respective images.

## Held-out results

The 42 screenshots contain 125 clear inventoried appearances, all localized by the HUD detector. Of those, 122 have known annotations and three are unidentified. The only known identity with no enrollment reference is the singleton magnet.

| Metric | RGB templates | Perceptual hash |
| --- | ---: | ---: |
| Same-item consistency | 4/10 (40.00%) | 7/10 (70.00%) |
| Same-item consistency among recognized | 5/5 (100%) | 9/9 (100%) |
| Different-item distinguishability | 1,318/5,939 (22.19%) | 3,805/5,939 (64.07%) |
| Different-item distinguishability among recognized | 1,318/1,318 (100%) | 3,805/3,805 (100%) |
| Recognition coverage and correct identity | 62/122 (50.82%) | 98/122 (80.33%) |
| Correct identity among recognized | 62/62 (100%) | 98/98 (100%) |
| Abstention rate on known annotations | 60/122 (49.18%) | 24/122 (19.67%) |
| False merges | 0/1,318 | 0/3,805 |
| False splits | 0/536 | 0/836 |
| Cross-slot consistency | 164/688 (23.84%) | 332/688 (48.26%) |
| Cross-slot consistency among recognized | 164/164 (100%) | 332/332 (100%) |
| Unidentified annotations accepted | 0/3 | 0/3 |
| Unenrolled magnet accepted | 0/1 | 0/1 |
| Frames with any duplicate ID | 0/42 | 0/42 |
| Frames with an unidentified detected slot | 33/42 | 20/42 |
| Frames blocked by inventory, including four hidden strips | 37/42 (88.10%) | 24/42 (57.14%) |

Perceptual hashing is the selected method in the checked-in model-backed config. It would let 18/42 evaluation frames pass the inventory gate, compared with 5/42 for templates. The option remains explicit in the config. Callers that omit `inventory_method` retain template matching, and the config supplies no actual references. Both methods continue to reject a frame with an unresolved or duplicate inventory ID.

| Annotated identity | All 50 fixtures | Held-out appearances | RGB correct | Hash correct |
| --- | ---: | ---: | ---: | ---: |
| Bottle | 40 | 32 | 27 | 32 |
| Match | 37 | 30 | 0 | 13 |
| Colored-chip stack | 20 | 17 | 17 | 17 |
| Rope | 20 | 17 | 0 | 12 |
| Paper | 13 | 10 | 10 | 10 |
| Chair leg | 7 | 5 | 0 | 5 |
| Chess piece | 4 | 3 | 3 | 3 |
| Bent pry tool | 3 | 2 | 2 | 2 |
| Fuse | 3 | 2 | 1 | 1 |
| Green gloves | 3 | 2 | 1 | 2 |
| Key | 2 | 1 | 1 | 1 |
| Magnet | 1 | 1 | 0 | 0 |
| Unidentified | 4 | 3 | — | — |

Across the 50 fixtures, 42 inventory layers are complete, four partial and four occluded. There are 157 annotated icons, including 153 named appearances in 12 groups. The four unidentified entries are two blue icons, a dark icon with a thin gold shaft, and a horseshoe-shaped icon with a plus marker. Their descriptions do not establish identity equivalence. One blue icon is on an enrollment screen and is excluded from both the reference bank and held-out scoring.

There were no exact normalized RGB or perceptual hash duplicates across differently named groups in this archive. Some one-, two-, and three-chip stacks share an identical perceptual hash. The `colored_chips` label pools stacks of one to five and supplies no individual chip IDs. The key has one held-out appearance, and the unenrolled magnet gives one rejection example, so neither supports a same-item stability score. Most remaining hash abstentions involve match and rope icons. Common icons recur from one archive without visit metadata. Independent room revisits, distinct instances with the same icon, other devices, altered HUDs, and real-device action outcomes remain unverified.

Member 2 still needs to decide whether and how memory can represent partial or unavailable inventory, resume after an observation abstention, and reconcile identity namespaces across saves. The adapter continues to stop before emitting inferred item gains or losses from unresolved inventory.

## Reproduce

```sh
python scripts/evaluate_inventory_identity.py --split development --output runs/inventory-development.json
python scripts/evaluate_inventory_identity.py --split held_out --output runs/inventory-held-out.json
```

The [development report](evaluations/world01-inventory-development.json) and [held-out report](evaluations/world01-inventory-held-out.json) contain reference boxes, per-appearance predictions, counts and per-frame availability. These CPU-only commands use neither model inference nor the frozen November 22 prediction archive.
