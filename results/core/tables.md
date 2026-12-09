# Results: core

450 runs. Cells are macro-F1, mean ± SD over seeds.

## Zero-shot transfer and the in-dialect ceiling (macro-F1)

| condition | lhsab (Levantine) | thsab (Maghrebi) | darija (Maghrebi) | saudi (Gulf) | egypt17 (Egyptian) | osact22 (Mixed) | mpold (Mixed) |
|---|---|---|---|---|---|---|---|
| AraBERT, target data only — all target data (ceiling) | 0.902 ± 0.004 | 0.843 ± 0.002 | 0.835 ± 0.003 | 0.939 ± 0.003 | 0.817 ± 0.014 | 0.830 ± 0.001 | 0.834 ± 0.004 |
| MARBERT, other Arabic datasets first | 0.861 ± 0.007 | 0.727 ± 0.015 | 0.666 ± 0.007 | 0.702 ± 0.007 | 0.809 ± 0.018 | 0.749 ± 0.005 | 0.797 ± 0.019 |
| MARBERT, target data only — all target data (ceiling) | 0.910 ± 0.003 | 0.826 ± 0.006 | 0.829 ± 0.006 | 0.933 ± 0.001 | 0.842 ± 0.005 | 0.842 ± 0.003 | 0.849 ± 0.010 |
| XLM-R, English (olid) zero-shot | 0.594 ± 0.005 | 0.558 ± 0.010 | 0.563 ± 0.007 | 0.560 ± 0.020 | 0.531 ± 0.027 | 0.557 ± 0.026 | 0.645 ± 0.022 |
| XLM-R, target data only — all target data (ceiling) | 0.814 ± 0.004 | 0.732 ± 0.013 | 0.650 ± 0.090 | 0.922 ± 0.005 | 0.730 ± 0.018 | 0.771 ± 0.003 | 0.611 ± 0.146 |
| mBERT, English (olid) zero-shot | 0.402 ± 0.009 | 0.413 ± 0.011 | 0.448 ± 0.015 | 0.388 ± 0.006 | 0.314 ± 0.001 | 0.402 ± 0.001 | 0.483 ± 0.009 |
| majority-class baseline | 0.384 | 0.388 | 0.412 | 0.376 | 0.371 | 0.394 | 0.454 |
| translate-test (nllb_dialect) + RoBERTa | 0.675 ± 0.005 | 0.574 ± 0.005 | 0.567 ± 0.008 | 0.643 ± 0.002 | 0.622 ± 0.012 | 0.609 ± 0.004 | 0.704 ± 0.006 |
| translate-test (nllb_msa) + RoBERTa | 0.692 ± 0.005 | 0.610 ± 0.006 | 0.604 ± 0.003 | 0.647 ± 0.004 | 0.668 ± 0.007 | 0.609 ± 0.004 | 0.704 ± 0.006 |

## Same conditions, AUROC (ranking quality, independent of the 0.5 threshold)

| condition | lhsab (Levantine) | thsab (Maghrebi) | darija (Maghrebi) | saudi (Gulf) | egypt17 (Egyptian) | osact22 (Mixed) | mpold (Mixed) |
|---|---|---|---|---|---|---|---|
| AraBERT, target data only — all target data (ceiling) | 0.963 ± 0.001 | 0.919 ± 0.001 | 0.919 ± 0.001 | 0.986 ± 0.001 | 0.921 ± 0.005 | 0.905 ± 0.003 | 0.944 ± 0.005 |
| MARBERT, other Arabic datasets first | 0.929 ± 0.004 | 0.831 ± 0.009 | 0.768 ± 0.022 | 0.766 ± 0.009 | 0.901 ± 0.007 | 0.847 ± 0.008 | 0.935 ± 0.002 |
| MARBERT, target data only — all target data (ceiling) | 0.967 ± 0.001 | 0.903 ± 0.002 | 0.911 ± 0.002 | 0.983 ± 0.001 | 0.912 ± 0.011 | 0.920 ± 0.005 | 0.948 ± 0.001 |
| XLM-R, English (olid) zero-shot | 0.698 ± 0.012 | 0.627 ± 0.006 | 0.676 ± 0.010 | 0.688 ± 0.018 | 0.656 ± 0.023 | 0.716 ± 0.010 | 0.763 ± 0.018 |
| XLM-R, target data only — all target data (ceiling) | 0.893 ± 0.006 | 0.812 ± 0.012 | 0.784 ± 0.056 | 0.976 ± 0.001 | 0.788 ± 0.008 | 0.855 ± 0.002 | 0.826 ± 0.023 |
| mBERT, English (olid) zero-shot | 0.605 ± 0.036 | 0.607 ± 0.003 | 0.610 ± 0.004 | 0.576 ± 0.028 | 0.504 ± 0.032 | 0.634 ± 0.011 | 0.644 ± 0.015 |
| translate-test (nllb_dialect) + RoBERTa | 0.714 ± 0.006 | 0.628 ± 0.006 | 0.659 ± 0.010 | 0.736 ± 0.002 | 0.648 ± 0.011 | 0.696 ± 0.007 | 0.795 ± 0.002 |
| translate-test (nllb_msa) + RoBERTa | 0.749 ± 0.008 | 0.673 ± 0.002 | 0.692 ± 0.004 | 0.724 ± 0.004 | 0.705 ± 0.010 | 0.696 ± 0.007 | 0.795 ± 0.002 |

## Predicted vs. true offensive rate in zero-shot conditions (calibration shift)

| condition | lhsab | thsab | darija | saudi | egypt17 | osact22 | mpold |
|---|---|---|---|---|---|---|---|
| MARBERT, other Arabic datasets first | 0.40 / 0.38 | 0.49 / 0.37 | 0.12 / 0.30 | 0.45 / 0.40 | 0.47 / 0.59 | 0.23 / 0.35 | 0.27 / 0.17 |
| XLM-R, English (olid) zero-shot | 0.20 / 0.38 | 0.24 / 0.37 | 0.13 / 0.30 | 0.17 / 0.40 | 0.21 / 0.59 | 0.12 / 0.35 | 0.17 / 0.17 |
| mBERT, English (olid) zero-shot | 0.01 / 0.38 | 0.02 / 0.37 | 0.02 / 0.30 | 0.01 / 0.40 | 0.02 / 0.59 | 0.00 / 0.35 | 0.02 / 0.17 |
| translate-test (nllb_dialect) + RoBERTa | 0.24 / 0.38 | 0.24 / 0.37 | 0.11 / 0.30 | 0.23 / 0.40 | 0.29 / 0.59 | 0.16 / 0.35 | 0.18 / 0.17 |
| translate-test (nllb_msa) + RoBERTa | 0.27 / 0.38 | 0.30 / 0.37 | 0.15 / 0.30 | 0.27 / 0.40 | 0.39 / 0.59 | 0.16 / 0.35 | 0.18 / 0.17 |

## Training fit (counts of runs)

"Did not fit": the last-epoch training loss was still at least 0.9 x the label entropy, i.e. barely better than predicting the class prior. Stage 1 (English or other-dialect training) is retrained with a new seed when this happens (docs/protocol.md); target training is not. "Constant": the same class for every test item.

| condition | k | runs | target training did not fit | constant predictions | stage 1 restarted | stage 1 failed |
|---|---|---|---|---|---|---|
| AraBERT, target data only | 100 | 21 | 0/21 | 0/21 | - | - |
| AraBERT, target data only | 500 | 21 | 0/21 | 0/21 | - | - |
| AraBERT, target data only | 2000 | 18 | 0/18 | 0/18 | - | - |
| AraBERT, target data only | full | 21 | 0/21 | 0/21 | - | - |
| MARBERT, other Arabic datasets first | 0 | 21 | - | 0/21 | 0/21 | 0/21 |
| MARBERT, other Arabic datasets first | 100 | 21 | 0/21 | 0/21 | 0/21 | 0/21 |
| MARBERT, other Arabic datasets first | 500 | 21 | 0/21 | 0/21 | 0/21 | 0/21 |
| MARBERT, target data only | 100 | 21 | 0/21 | 0/21 | - | - |
| MARBERT, target data only | 500 | 21 | 0/21 | 0/21 | - | - |
| MARBERT, target data only | 2000 | 18 | 0/18 | 0/18 | - | - |
| MARBERT, target data only | full | 21 | 0/21 | 0/21 | - | - |
| XLM-R, English (olid) zero-shot | 0 | 21 | - | 0/21 | 7/21 | 0/21 |
| XLM-R, English first | 100 | 21 | 0/21 | 0/21 | 7/21 | 0/21 |
| XLM-R, English first | 500 | 21 | 0/21 | 0/21 | 7/21 | 0/21 |
| XLM-R, English first | 2000 | 18 | 0/18 | 0/18 | 6/18 | 0/18 |
| XLM-R, target data only | 100 | 21 | 0/21 | 2/21 | - | - |
| XLM-R, target data only | 500 | 21 | 3/21 | 5/21 | - | - |
| XLM-R, target data only | 2000 | 18 | 4/18 | 1/18 | - | - |
| XLM-R, target data only | full | 21 | 0/21 | 1/21 | - | - |
| mBERT, English (olid) zero-shot | 0 | 21 | - | 0/21 | 0/21 | 0/21 |
| translate-test (nllb_dialect) + RoBERTa | 0 | 21 | - | 0/21 | 0/21 | 0/21 |
| translate-test (nllb_msa) + RoBERTa | 0 | 21 | - | 0/21 | 0/21 | 0/21 |

## Learning curve: lhsab (Levantine (Syrian / Lebanese))

| condition | 100 | 500 | 2000 | full |
|---|---|---|---|---|
| AraBERT, target data only | 0.825 ± 0.007 | 0.875 ± 0.009 | 0.896 ± 0.002 | 0.902 ± 0.004 |
| MARBERT, other Arabic datasets first | 0.882 ± 0.012 | 0.894 ± 0.006 |  |  |
| MARBERT, target data only | 0.842 ± 0.009 | 0.887 ± 0.009 | 0.899 ± 0.003 | 0.910 ± 0.003 |
| XLM-R, English first | 0.723 ± 0.016 | 0.766 ± 0.011 | 0.810 ± 0.006 |  |
| XLM-R, target data only | 0.664 ± 0.021 | 0.722 ± 0.019 | 0.762 ± 0.014 | 0.814 ± 0.004 |

## Learning curve: thsab (Tunisian)

| condition | 100 | 500 | 2000 | full |
|---|---|---|---|---|
| AraBERT, target data only | 0.737 ± 0.034 | 0.796 ± 0.003 | 0.819 ± 0.006 | 0.843 ± 0.002 |
| MARBERT, other Arabic datasets first | 0.764 ± 0.014 | 0.782 ± 0.005 |  |  |
| MARBERT, target data only | 0.725 ± 0.010 | 0.770 ± 0.020 | 0.807 ± 0.003 | 0.826 ± 0.006 |
| XLM-R, English first | 0.645 ± 0.014 | 0.704 ± 0.002 | 0.735 ± 0.005 |  |
| XLM-R, target data only | 0.508 ± 0.082 | 0.550 ± 0.140 | 0.608 ± 0.076 | 0.732 ± 0.013 |

## Learning curve: darija (Moroccan (Darija))

| condition | 100 | 500 | 2000 | full |
|---|---|---|---|---|
| AraBERT, target data only | 0.663 ± 0.024 | 0.752 ± 0.003 | 0.788 ± 0.007 | 0.835 ± 0.003 |
| MARBERT, other Arabic datasets first | 0.750 ± 0.020 | 0.777 ± 0.008 |  |  |
| MARBERT, target data only | 0.710 ± 0.025 | 0.759 ± 0.014 | 0.790 ± 0.004 | 0.829 ± 0.006 |
| XLM-R, English first | 0.637 ± 0.024 | 0.679 ± 0.006 | 0.717 ± 0.005 |  |
| XLM-R, target data only | 0.549 ± 0.107 | 0.574 ± 0.140 | 0.575 ± 0.131 | 0.650 ± 0.090 |

## Learning curve: saudi (Saudi)

| condition | 100 | 500 | 2000 | full |
|---|---|---|---|---|
| AraBERT, target data only | 0.862 ± 0.009 | 0.902 ± 0.007 | 0.920 ± 0.006 | 0.939 ± 0.003 |
| MARBERT, other Arabic datasets first | 0.824 ± 0.016 | 0.893 ± 0.014 |  |  |
| MARBERT, target data only | 0.839 ± 0.022 | 0.900 ± 0.005 | 0.920 ± 0.001 | 0.933 ± 0.001 |
| XLM-R, English first | 0.753 ± 0.027 | 0.839 ± 0.014 | 0.884 ± 0.007 |  |
| XLM-R, target data only | 0.743 ± 0.023 | 0.841 ± 0.028 | 0.889 ± 0.008 | 0.922 ± 0.005 |

## Learning curve: egypt17 (Egyptian)

| condition | 100 | 500 | full |
|---|---|---|---|
| AraBERT, target data only | 0.781 ± 0.031 | 0.812 ± 0.020 | 0.817 ± 0.014 |
| MARBERT, other Arabic datasets first | 0.834 ± 0.005 | 0.848 ± 0.017 |  |
| MARBERT, target data only | 0.797 ± 0.017 | 0.825 ± 0.011 | 0.842 ± 0.005 |
| XLM-R, English first | 0.646 ± 0.017 | 0.728 ± 0.019 |  |
| XLM-R, target data only | 0.647 ± 0.008 | 0.699 ± 0.012 | 0.730 ± 0.018 |

## Learning curve: osact22 (Mixed (no per-tweet dialect label))

| condition | 100 | 500 | 2000 | full |
|---|---|---|---|---|
| AraBERT, target data only | 0.709 ± 0.033 | 0.786 ± 0.006 | 0.818 ± 0.002 | 0.830 ± 0.001 |
| MARBERT, other Arabic datasets first | 0.806 ± 0.013 | 0.817 ± 0.008 |  |  |
| MARBERT, target data only | 0.739 ± 0.062 | 0.805 ± 0.006 | 0.832 ± 0.004 | 0.842 ± 0.003 |
| XLM-R, English first | 0.673 ± 0.014 | 0.701 ± 0.008 | 0.729 ± 0.009 |  |
| XLM-R, target data only | 0.630 ± 0.004 | 0.676 ± 0.025 | 0.701 ± 0.017 | 0.771 ± 0.003 |

## Learning curve: mpold (Mixed (no per-comment dialect label))

| condition | 100 | 500 | 2000 | full |
|---|---|---|---|---|
| AraBERT, target data only | 0.704 ± 0.022 | 0.804 ± 0.006 | 0.834 ± 0.006 | 0.834 ± 0.004 |
| MARBERT, other Arabic datasets first | 0.820 ± 0.023 | 0.835 ± 0.008 |  |  |
| MARBERT, target data only | 0.751 ± 0.044 | 0.814 ± 0.002 | 0.841 ± 0.012 | 0.849 ± 0.010 |
| XLM-R, English first | 0.669 ± 0.025 | 0.727 ± 0.015 | 0.778 ± 0.023 |  |
| XLM-R, target data only | 0.486 ± 0.056 | 0.454 ± 0.000 | 0.619 ± 0.145 | 0.611 ± 0.146 |
