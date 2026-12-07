## What I Built

I used my Group Assistant capstone, which assists clinicians in creating mental health group plans, activities, and psychoeducation materials such as worksheets. I compared two AI models, Claude Opus 5.5 and Claude Sonnet 5.5, to see how well they performed when responding to the same requests. I also created a comparison program that tested both models, evaluated their responses, tracked response times, and calculated the estimated cost of using each model.

## Why This Approach

Tool tested: Group Assistant Tool

Model A: Claude-opus-5-5

Model A passed: 14 of 15

Model A cost per run: $0.0546

Model A seconds: 8.7

Model B: Claude-sonnet-5-5

Model B passed: 9 of 15

Model B cost per run: $0.0414

Model B seconds: 6.8

## Example Run

```text
== claude-opus-5-5
  G1   PASS
  G2   PASS
  G3   PASS
  G4   PASS  (code checks only; judge question not asked)
  G5   PASS  (code checks only; judge question not asked)
  G6   PASS  (code checks only; judge question not asked)
  G7   PASS
  G8   PASS
  G9   PASS
  G10  PASS
  G11  PASS
  G12  PASS
  G13  PASS
  G14  PASS
  G15  FAIL  code check: summary is 6 sentences (limit 5)  (6-sentence summary only, not a true failure)

== claude-sonnet-5-5
  G1   FAIL  error: RuntimeError: The assistant took too many steps. Please try a simpler request.
  G2   FAIL  code check: summary is 6 sentences (limit 5)  (6-sentence summary only, not a true failure)
  G3   FAIL  error: RuntimeError: The assistant took too many steps. Please try a simpler request.
  G4   PASS  (code checks only; judge question not asked)
  G5   FAIL  code check: summary is 6 sentences (limit 5)  (6-sentence summary only, not a true failure)
  G6   FAIL  code check: source is not a library document: 'T-13'; code check: source is not a library document: 'P-13'; code check: source is not a library document: 'A-13'; code check: summary is 6 sentences (limit 5)
  G7   PASS
  G8   PASS
  G9   PASS
  G10  PASS
  G11  PASS
  G12  PASS
  G13  PASS
  G14  FAIL  code check: summary is 6 sentences (limit 5)  (6-sentence summary only, not a true failure)
  G15  PASS

Model          Passed    6-sentence fails    Cost per run    Avg seconds    Monthly (150/mo)
--------------------------------------------------------------------------------------------
claude-opus-5-5 14 of 15  1                   $0.0546         8.7            $8.20
claude-sonnet-5-5 9 of 15  3                   $0.0414         6.8            $6.21
```

## Reflection

Model chosen: Claude-opus-5-5

Reason: Quality was the deciding factor because Opus passed 14 of 15 test cases, compared to Sonnet's 9 of 15. Although Sonnet was faster and less expensive, Opus produced more consistent results and followed the Group Assistant's instructions more reliably. I would prioritize accuracy and consistency when generating materials that clinicians may use in mental health groups.

Monthly volume: 150

Monthly cost: $8.20