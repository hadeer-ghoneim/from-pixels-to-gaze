# Changelog

## Scope correction
- Removed temporal/time-window and fixation-duration analysis.
- Removed visual-angle conversion and foveal/peripheral interpretations.
- Retained/restored ordinal scanpath summaries and visualizations using fixation order only.
- Retained/restored consecutive-fixation displacement and direction summaries in image pixels.
- Retained/restored exploratory spatial revisit/IOR-related analysis without time criteria; outputs are not interpreted as proof of IOR.
- Retained the eight image-feature families, family-level integration, and saliency-model work.

## Runtime bug fixes merged from external review
- Fixed color-family integration for the stored `color_contrast` array: its sigma axis is split into independent 2-D maps before aggregation.
- Grouped fixation rows by image once before grouped model evaluation, avoiding repeated full-table filtering during density-map construction.
- Made the integrated runner retain records when the optional `condition` key is absent or null; explicitly non-freeview records remain excluded.
- Removed unused imports from the integrated runner and image-manifest script.
- Added regression tests for the stored multi-sigma color shape and equivalence of grouped versus DataFrame fixation lookup.
