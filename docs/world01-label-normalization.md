# World 01 label normalization

Task 5 re-scores the frozen November 22 predictions and the existing CPU saved-box replay. The nine complete world layers are primary. The supplementary scope adds 38 partial world layers. The three development images are excluded.

## Frozen rules

The historical November scorer already case-folded labels, normalized whitespace and hyphens/underscores, removed a leading article, and applied exact aliases such as `fish tank → aquarium`, `refrigerator → fridge` and several phrases for metal or golden keys. It accepted either the annotation ID or a specific annotated kind. It also allowed associations such as `oven → stove`, `tap → faucet`, and `panel` or `keypad → puzzle panel`. The historical column retains these rules verbatim.

The new mapping reuses the historical lexical normalization, removes trailing periods, and draws exact synonyms from the existing grounding classes and a subset of the historical table. It retains aliases such as `fish tank`, `microwave oven`, `cupboard`, `bookcase`, `couch`, and explicitly listed key descriptors. It keeps `oven` and `stove` separate, preserves `keypad` as its own name, and leaves bare `tap` and `panel` ambiguous. It does not strip arbitrary size, color, relationship, or component words. Generic or uncertain labels abstain from semantic identity. An annotation uses its specific kind as its canonical name or its descriptive ID when the kind is generic. An explicitly unknown annotation remains unknown. Predictions marked unsupported in the saved replay remain unresolved even when their proposed name is available.

Coarse roles start with the existing Observation lookup and add explicit terms from the fixture schema and common object categories. A key and a bottle are both items and remain different canonical object names. An authoritative UI layer maps to `ui`. HUD-only names inside a world layer are ambiguous evidence. A bare world button retains its object name without a definite coarse role, while an explicit keypad button can map to `puzzle`. These evaluation rules do not change grounding, hotspot IDs, action routing, or Observation abstention.

The mapping was fixed from the prior alias lists, the Observation kind vocabulary, and the annotation schema before the retrospective score. No synonym was selected using the resulting matches.

## Scoring

The historical semantic matcher filters candidate pairs by its label rules before one-to-one IoU matching. It excludes unknown annotated identities and predictions that overlap only those unknown identities at the threshold. This can change both its denominator and its assignment compared with the class-agnostic geometry matcher.

The new metrics reuse the exact one-to-one geometry pairs at IoU ≥ 0.50. They never relink a prediction to a different annotation to improve semantic agreement. Canonical precision and recall use matching canonical assignments divided by all scored world predictions and all reviewed world annotations respectively. Coarse precision and recall use matching non-unknown kinds over the same denominators. Agreement divides the same numerator by all geometry pairs. The JSON also reports agreement among pairs with usable mappings on both sides. Two unknowns receive no credit. Unknown and ambiguous label counts are separate. Unknown-kind counts also include specific objects with no supported coarse role.

Geometry precision and recall, center hit rate, object coverage, and box counts retain their Task 1 values. Partial layers can leave valid objects unannotated, so supplementary results describe the reviewed boxes only. Coarse agreement can reflect a role match despite an incorrect object label.

## Results

| Scope and variant | Historical label precision / recall | Canonical precision / recall | Coarse-kind precision / recall | Label agreement on geometry pairs | Kind agreement on geometry pairs |
| --- | --- | --- | --- | --- | --- |
| **Complete (9), frozen T4** | 0/23 (0%) / 0/46 (0%) | 0/23 (0%) / 0/46 (0%) | 0/23 (0%) / 0/46 (0%) | 0/5 (0%) | 0/5 (0%) |
| **Complete (9), CPU replay** | 0/19 (0%) / 0/46 (0%) | 0/19 (0%) / 0/46 (0%) | 0/19 (0%) / 0/46 (0%) | 0/5 (0%) | 0/5 (0%) |
| All reviewed (47), frozen T4 | 17/440 (3.86%) / 17/238 (7.14%) | 17/445 (3.82%) / 17/245 (6.94%) | 6/445 (1.35%) / 6/245 (2.45%) | 17/50 (34.00%) | 6/50 (12.00%) |
| All reviewed (47), CPU replay | 17/403 (4.22%) / 17/238 (7.14%) | 17/406 (4.19%) / 17/245 (6.94%) | 6/406 (1.48%) / 6/245 (2.45%) | 17/50 (34.00%) | 6/50 (12.00%) |

The 17 historical matches and 17 canonical matches are equal in count. The new denominators include seven unknown world annotations and the predictions excluded by historical matching around them. Among reviewed geometry pairs with usable mappings on both sides, canonical labels agree on 17/47 and coarse kinds on 6/6 for both variants. Only six pairs support a coarse comparison, and 44 of 50 reviewed pairs receive no coarse agreement credit. The complete scope has five usable label pairs and zero usable kind pairs. The normalization results do not establish any improvement in model recognition.

| Scope and variant | Unknown / ambiguous predicted labels | Unknown predicted kind | Unknown / ambiguous annotation labels | Unknown annotation kind |
| --- | --- | ---: | --- | ---: |
| Complete, frozen T4 | 0/23 / 0/23 | 14/23 | 0/46 / 0/46 | 32/46 |
| Complete, CPU replay | 0/19 / 0/19 | 10/19 | 0/46 / 0/46 | 32/46 |
| All reviewed, frozen T4 | 0/445 / 0/445 | 394/445 | 7/245 / 0/245 | 153/245 |
| All reviewed, CPU replay | 15/406 / 0/406 | 358/406 | 7/245 / 0/245 | 153/245 |

## Error examples

| Evidence | World 01 example |
| --- | --- |
| Canonical synonym match | In the living-room overview with four chips and the pry tool, `fish tank` matches `aquarium` at IoU 0.897. The November alias already credited this match. |
| Correct geometry, wrong label | In the microwave dial diagram, `small key` overlaps `dial_top_left` at IoU 0.933. Removing the size descriptor leaves `key`, which still disagrees with `dial diagram`. |
| Correct coarse role, semantic mismatch | In the living-room chair-leg pickup view, `box` overlaps `sofa_box` at IoU 0.848. Both map to `container`, while the saved label does not identify the sofa box. The synthetic key-versus-bottle test also confirms that a shared `item` kind supplies no semantic credit. |
| Unresolved label | In the tipped-bin view, `small gloves` overlaps the unknown annotation `green_object` at IoU 0.816, so there is no semantic credit. The same replay also retains an unrelated box marked unknown with proposed label `cabinet cupboard`. |
| Missed object | The closed microwave frame has an annotated `microwave_door` and zero world predictions. Label rules cannot recover its box. |

## Reproduce

```powershell
python scripts/audit_perception.py "$env:USERPROFILE/Downloads/world01-qwen-dino-results.zip" --label-metrics --output runs/world01-task5.json
```

The audit verifies the original archive SHA-256 `4d552a0677f40c4227e297fb1c560b067e2dc7ca5778beb0df3b60a12e93988d` and the 47 screenshot and annotation hashes. The [separate Task 5 result](evaluations/world01-task5.json) records both variants, the mapping tables, matching numerators and denominators, and example pairs. The report reuses the saved boxes and performs no fresh inference. The standalone evaluator can also add world label metrics with `--label-metrics`.
