# Reproducibility notes

The repository is deliberately limited to data processing and analysis. It does not include code that formats manuscript tables, creates article figures, edits Word documents, or prepares publication layouts.

The anonymised panel is the public analytical input. Restricted source records remain outside the repository.

The machine-learning benchmark uses a fixed chronological split and fixed random seed. Small cross-platform differences in random-forest metrics can occur because compiled numerical libraries and parallel tree construction may differ by environment. The substantive model ranking should remain unchanged.
