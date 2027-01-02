# Residual transfer for reservoir forecasting

This package supports score-level reproduction. Historical inputs and model checkpoints are not required to recompute tables from saved losses.

From revision3, with Python, NumPy and pandas installed, run

    python temporal5_stats.py

This regenerates outputs/temporal5/contrasts.csv, quarters.csv and rmse.csv. The historical files named YYYY-MM-DD_SEED.csv contain one row per eligible site, with the number of common forecast origins and five lead-pooled mean squared errors in squared percentage points. Each target occurs once in each of three seed files per quarter. Donor lists are quarter-specific. The pretrained row label in the paper corresponds to adapted, the matched random arm to scratch and the direct PatchTST to patch. The block column denotes quarter-block length. Only the first three rows at block length two form the Holm family.

The range sensitivity was added after primary scoring. Join range_flags.csv on site and q, compute the within-row log MSE ratio, average within each flag over the three seeds and available reservoir-quarter pairs, then exponentiate. The flags refer to any available raw reading in the calendar quarter. The code that creates flags requires the ONS files. For the development comparison, outputs/moe/summary.csv uses the raw panel. The raw-prefixed files contain scale-normalized MSE, with scale in original units. Multiply the square root of MSE by scale to recover RMSE.

Run paper/residual_figures.py with matplotlib, NumPy and pandas to regenerate the two vector figures. The separate LaTeX archive includes the finished figures.

The original training scripts, protocol and checksum record are supplied for inspection. Full retraining also requires the Foreblocks checkout and its Python environment, a CUDA GPU, and the ONS monthly hourly files for 2010 through 2012 in revision3/archive. See https://dados.ons.org.br/dataset/dados_hidrologicos_ho. The local freeze covers the historical study. The actual archive can change after publication. No raw observations or trained weights are included.
