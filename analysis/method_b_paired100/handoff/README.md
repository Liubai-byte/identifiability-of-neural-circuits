# Method B paired100 comparison handoff

This directory is the Method B side of the comparison interface. It does not
contain A/B/C correlation results.

Repository ownership is explicit: A/B/C method owners submit validated scores;
D consumes those outputs and performs cross-method consistency, split-half
stability, and intervention summaries. Accordingly, Method B supplies:

- `scores_by_role_5.json`: the preregistered five-role projection, 130 cells
  per condition (`26 layers × 5 roles`);
- `scores_by_role_6_query_addendum.json`: 156 cells per condition, with `query`
  explicitly marked as derived from `answer_position` rather than an attached
  role;
- `handoff_manifest.json`: source paths, SHA-256 values, absolute-grid counts,
  role positions, and projection counts.

The English grid must not be truncated to positions 0–12, and the Chinese grids
must not be zero-padded to 15 positions. D may compare complete absolute grids
only within the same language condition. Cross-language comparisons use the
five-role projection; the six-role version is a separately labelled addendum.

Reproduce from the repository root:

```bash
python3 scripts/prepare_method_b_paired100_handoff.py
```
