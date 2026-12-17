# Experimental collectible recovery

Copy `configs/model_perception.yaml` to a separate server configuration and add these entries below
`perception.options`. Start Colab with that config path.

```yaml
direct_grounding: true
collectible_recovery:
  enabled: true
  close_up_vocabulary: true
  max_model_calls: 18
  max_recovery_calls: 9
```

The two experiments are independently opt-in. Direct grounding alone adds candidate telemetry on Qwen passes.
Recovery can use DINO evidence with direct grounding disabled. The close-up vocabulary adds key, magnet, fuse,
and coin prompts when scene analysis omits a collectible. The regular hybrid, reuse, box, and HUD switches
retain their existing configuration.

Qwen is asked for semantics and up to eight boxes in the same generation. Invalid box records are rejected.
If the response fails scene validation, the second generation uses the scene-only retry prompt. The audit
includes the original model-space boxes, the actual resized input dimensions, and mapped screenshot boxes.
Qwen boxes can corroborate a DINO box. They never become tap targets on their own.

The recovery pass uses full-frame DINO, a parent or foreground crop, one Qwen-seeded crop when available,
and up to six overlapping tiles. Remaining calls can verify singleton detections in a tighter crop.
A strong DINO proposal needs overlapping evidence from a different input region or Qwen. Tiny or spatially
conflicting proposals require a strong local crop plus a second strong crop or a Qwen match. Independent
instances can each be accepted. The current HUD and occupied inventory boxes are excluded. History can
associate a fresh box with a prior ID. Agent taps on recovered items use the current observation box.

The observation limit counts Qwen generation attempts and DINO forward batches of up to eight prompts.
It includes any generic hybrid pass and full fallback. The recovery limit caps the subset spent on collectible
search. Both limits apply when recovery is enabled. They accept ranges of 4–32 and 1–12, respectively.
When there are collectible search prompts, up to two batches are reserved for recovery before optional model
work consumes the budget. A detected collectible in a room reference or generic pass triggers a fresh full
check. Only names carry into that check. Room frames with accepted collectibles require an exact decoded
pixel match for reuse. Exact cache hits use zero model calls.

Inspect `inference.direct_grounding`, `inference.collectible_recovery`, and `inference.model_calls` in
`/observe` responses or the recorder. The recovery audit includes search regions, prompts, proposed boxes,
corroboration, rejection reasons, and the consumed budget. Reused audits describe the original inference.

## Small fixture comparison

Run from the repository root with the `vision,qwen-dino` extras installed.

```sh
python scripts/evaluate_collectible_recovery.py --list
python scripts/evaluate_collectible_recovery.py --device cuda
```

The runner compares direct Qwen, one full-frame DINO pass, six fixed DINO tiles, and the combined method
on two positive fixtures and one covered-recess control. It reports top-ranked tap hits, false tap
candidates, abstentions, and stage latency. Fixture annotations are scoring inputs. The timed Qwen pass
shares its semantic and box output with the combined mode, and weights stay resident across cases.
The output measures proposal quality on November fixtures. Device-reported inventory gains and the
December failed screenshots still require a separate phone evaluation.
