# COCO-FreeView Dataset Inspection Report — TEMPLATE

> Fill in ONLY from the actual files and official documentation. Do not copy
> values from memory or from other papers. Write "unknown" where unknown.
> `python -m src.data.dataset_inspection` produces computed sections to paste here.

- Date inspected: ____  Inspector: ____  Dataset version / source URL: ____

## 1. Dataset files inspected
| alias | path | format | role | rows | columns |
|---|---|---|---|---|---|
| | | | | | |

## 2. Column names and data types (one table per file)
| file | column | dtype | meaning (from documentation) | maps to logical key |
|---|---|---|---|---|
| | | | | |

## 3. Missing-value summary
| file | column | n missing | % missing | notes |
|---|---|---|---|---|

## 4. Duplicate summary
- Fully duplicated rows per file: ____
- Duplicates on (image, participant, order): ____
- Duplicates on (image, participant, x, y): ____
- Nested / list-valued cells present? ____ (if yes, how they were expanded and why)

## 5. Image and participant counts
- Unique images: ____  Unique participants: ____
- Records per image / per participant (min / median / max): ____
- Fully crossed design (every participant saw every image)? ____
- Images/participants present in some tables but not others: ____

## 6. Coordinate conventions (confirm from documentation, then from overlays)
| item | value | evidence (doc section / overlay figure) |
|---|---|---|
| units (pixel / normalized) | | |
| index base (0 / 1) | | |
| pixel reference (pixel_center / continuous_edge) | | |
| origin (top-left / other) | | |
| x/y order or swapped | | |
| image dimension source | | |
| Final config values entered in `configs/dataset_config.yaml` | | |

## 7. Fixation order and duration
- Fixation order available / reliable? ____ (start value, contiguity, duplicates)
- Duration available? ____ units: ____ (documented, not assumed)
- Decision on temporal analyses (excluded) / spatial saccade-displacement analyses (pixel-based): ____

## 8. Validation results
- Valid / unverified / suspicious / invalid counts: ____ (bounds fully resolved? ____)
- Image-dimension join: unmatched ids ____, conflicting ids ____, duplicate metadata rows ____
- Reason breakdown: ____
- Reviewed examples and decision (keep / exclude / investigate): ____

## 9. Potential data-quality issues


## 10. Unresolved questions

