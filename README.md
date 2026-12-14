# Prediction collapse in frozen encoder classifiers

Code, aggregate results and binary-task split indices/model margins by Sourabh Mishra. Version v1.3 includes the completed three-split/five-seed grid and the saved-margin analyses underlying manuscript Tables 9 and D12–D14. MIT applies to original code and author-generated results; source datasets retain their own terms. No manuscript or saved experiment-plan files are included.

## Verify the release

Run `python review/verify_release.py`, `python review/verify_major_revision.py` and `python review/verify_v13.py` from the repository root. These standard-library commands check hashes, aggregate coverage and metric consistency without fitting models. `verify_v13.py --assemble` also reconstructs and verifies the binary-margin ZIP in a local review_outputs directory. The 45 MiB parts are tracked in Git so the repository archive contains the full exported package. No Git LFS or external dataset download is required to inspect the indices, hashes or margins.

## Evidence map

- `results/major_revision_r1/`: 540 neural heads, 180 logistic probes, 1,080 original auxiliary fit records, all saved endpoints and decision-rule/cutoff summaries.
- `results/saved_margin_analyses/full_grid_uncertainty/`: all 2,700 paired fixed-model contrasts; 2,000 normalized-text-group bootstrap replicates per contrast; five Holm families of 540 exact McNemar references.
- `results/saved_margin_analyses/calibration_selection/`: 720 intercept-only fits, 540 wider-temperature fits, 12,960 validation/test mapping evaluations, and seven-saved-state selection controls for 270 unweighted heads.
- `analysis/r1_full_grid_uncertainty.py` and `analysis/r1_calibration_selection.py`: numerical analysis engines used for those results. The calibration engine also exports indices and margins. They read existing frozen private execution inputs; they do not retrain encoders or classifier heads. Public verification needs no private input paths.
- `data/binary_indices_margins/`: exact exported score/index ZIP in ordered parts, source-record ID mapping and reconstruction metadata.
- Other folders retain the earlier 2026 training/preprocessing code and aggregate controls, including the supporting graph and task-distinct Monant stance analyses.

## Scope

Bootstrap intervals condition on fixed saved models and evaluated populations; they do not estimate uncertainty over retraining or new source populations. Overlapping splits, recurring seeds and repeated target evaluations are not independent replications. McNemar references assume independent rows, unlike the grouped bootstrap. Calibration fits only source validation, reused without nesting; no target labels fit mapping parameters. Source-test and transfer metrics remain separate. The seven-state reweighted selection control is not full-history reweighted stopping. Monant is not a fourth binary article-truth benchmark.

Source texts, source labels, expert annotations, embeddings and model weights are excluded. Acquire source datasets from their owners and reconstruct the exact hashed snapshots to replay metrics using labels. See `docs/DATA_ACCESS.md` and `RIGHTS.md`. Public margin metadata are not source-data rights grants.

## Citation

Version v1.3 was archived in Zenodo at https://doi.org/10.5281/zenodo.25196525 . The earlier DOI https://doi.org/10.5281/zenodo.23445417 identifies v1.0.0 and must not be attributed to v1.3. Release: https://github.com/sourabhmishra83/prediction-collapse-frozen-encoders-release/releases/tag/v1.3 . CITATION.cff supplies the verified version DOI. The DOI was added to current GitHub citation metadata after archival; the v1.3 tag and its Zenodo source snapshot remain unchanged.
