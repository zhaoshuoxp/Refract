<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon-dark.png">
    <img src="docs/images/icon-light.png" width="128" alt="Refract icon">
  </picture>
</p>

<h1 align="center">Refract</h1>

<p align="center">Graphs and statistics for scientists, in a free desktop app that opens and saves <code>.prism</code> and <code>.pzfx</code> project files.</p>

Refract lets you keep working on projects that colleagues made in GraphPad Prism, and hand them back. It reads the data tables, analyses, graphs and layouts of a project, lets you edit them, and saves a file that Prism opens as its own.

> Refract is an independent project. It is not affiliated with, endorsed by or sponsored by GraphPad Software, LLC or Dotmatics. GraphPad and Prism are trademarks of GraphPad Software, LLC; they are used here only to say which files Refract can open and save.

## What it does

- **Data tables:** XY, column, grouped, contingency, survival, parts of whole, nested and multiple variables, with replicates, entered mean/SD/SEM and excluded values.
- **Graphs:** 100 graph types across the eight table kinds, edited on the canvas: select any element (a bar, a data set, a text, a significance bracket) to move, resize or format it; right-click menus; colour schemes; fill patterns; drawn lines, arrows, brackets and shapes. Export to PNG, PDF and SVG.
- **Analyses (49 in the New Analysis dialog):** descriptive statistics, normality and outlier tests, t tests and their nonparametric versions, one-, two- and three-way ANOVA with multiple comparisons, nested tests, correlation, linear, nonlinear (curve fitting), Deming and logistic regression, standard curves, survival curves, ROC and Bland-Altman, contingency tests, multiple regression, Cox regression, PCA, hierarchical and k-means clustering, splines and smoothing, and data transforms.
- **Reproducible outside the app:** File ▸ Export Table with Scripts writes a data table as CSV with Python scripts that recompute its analyses and redraw its graphs, with every setting and format option written out. They use the same code as the app, so the results are identical value for value and the graphs drawn identically, every shape, text and coordinate. Each script checks its output against the app's and says so: on x86 processors a p value can differ in its 16th digit (linear algebra rounding), and on Windows a few pixels of a PNG along line edges.
- **Checked against Prism:** every analysis is compared value for value with Prism 11.1 on generated data sets; the few known differences (for example random simulations) are listed in [docs/format/findings.md](docs/format/findings.md).
- **Light and dark:** the app follows the system theme, or stays in the one you choose.
- **Your own setup:** choose the toolbar's groups and commands and their order, and set defaults for new graphs, analyses, exports and printing in Settings.

## Screenshots

<p align="center">
  <img src="docs/images/screenshot-graph-light.png" width="860" alt="A grouped bar graph in Refract, with both data sets selected for formatting">
</p>

| Data table | Results | Dark mode |
|---|---|---|
| <img src="docs/images/screenshot-table-light.png" width="280" alt="Data table"> | <img src="docs/images/screenshot-results-light.png" width="280" alt="One-way ANOVA results"> | <img src="docs/images/screenshot-graph-column-dark.png" width="280" alt="Column graph with significance brackets in dark mode"> |

All screenshots use Refract's built-in sample tables.

## Compared with Prism

Refract covers the everyday work of a Prism project: entering data, the common analyses and graphs, editing them, and exchanging files. It does not try to be a copy of Prism, and some of Prism's features are not there yet.

| | GraphPad Prism 11 | Refract |
|---|---|---|
| Price and license | Commercial, subscription | Free, GPL-3.0 open source |
| Platforms | macOS, Windows | macOS (Apple silicon and Intel), Windows (x64), Linux (x64 and arm64) |
| Data table kinds | 8 | The same 8 |
| Graph types | Many, with more variants per type | 100, 72 of them saved as Prism's own graph type |
| Analyses | The full menu, including simulations | 49 in the dialog, Simulate Data and Generate Curve, with nearly all of their options: weighted fits and equations you type, stepwise regression, comparisons after every ANOVA |
| Graph editing | Full | Select, move, resize and format any element; colour schemes; drawn objects |
| Layouts | Yes | Yes (Letter or A4 pages) |
| Opens `.prism` / `.pzfx` | Yes / Yes | Yes / Yes |
| Saves `.prism` / `.pzfx` | Yes / Yes | Yes / data-table edits only |
| Scripting | Prism scripts | Command line (`python -m refract`) |

## Graphs side by side

Refract's sample tables, saved by Refract and drawn by Prism 11.1 (left of each pair, from its PDF export) and by Refract (right), here with the Misty Blue and Peach colour scheme (the heat map keeps its own colours):

<p align="center"><img src="docs/images/compare-prism.png" width="900" alt="The same graphs drawn by Prism and by Refract"></p>

## Statistics checked against Prism

Every analysis was created in documents of generated data, computed by Prism 11.1 itself, and compared with Refract result by result. "Equal" means equal to about 1e-9 relative or better.

| Analyses | How they were checked | Result |
|---|---|---|
| Descriptive statistics, t tests and their nonparametric versions (7 designs) | 60 generated data pairs | 112 result fields equal; Prism's exact Kolmogorov-Smirnov P differs in one rare case (a rounding quirk in Prism) |
| One-sample tests, normality tests (Shapiro-Wilk, D'Agostino-Pearson, Anderson-Darling, K-S) | 6 tables x 13 sample sizes x 7 settings | 2,699 fields equal |
| One-way ANOVA, Brown-Forsythe and Welch, Kruskal-Wallis, Friedman, repeated measures, multiple comparisons (Tukey, Dunnett, Sidak, Holm, Dunn, FDR...) | 20 data sets x 19 settings | 3,300+ fields equal |
| Two-way ANOVA (ordinary and repeated measures), simple effects | generated tables, 17 post-test settings | all equal (1,649 post-test fields) |
| Repeated measures with missing values (mixed model) | 6 one-way and 5 two-way patterns | equal, except Dunnett's test after a one-way mixed fit (about 3 % on P) |
| Three-way ANOVA | 7 cases, unbalanced and with missing values | all values equal |
| Multiple t tests, frequency distributions, outliers (ROUT, Grubbs), Bland-Altman | generated tables | all compared fields equal |
| Correlation, linear regression, contingency tables (Fisher, chi-square, relative risk, odds ratio) | 18 XY and 16 contingency tables | all equal |
| Nonlinear regression (curve fits, profile-likelihood CIs, model comparison, ROUT) | 14 data sets x 4 settings | equal; a few fits differ in the 6th digit because Prism stops at its "medium" convergence (Refract's sum of squares is lower or equal). Another 300 fits with weights, typed equations and the diagnostics: equal, with the differences listed in findings.md |
| Survival (Kaplan-Meier, log-rank, Gehan-Breslow-Wilcoxon, hazard ratios) | 16 tables with 2-4 groups and tied times | all fields equal |
| Simple and multiple logistic regression, multiple linear regression, Cox regression | 10 tables each | equal; the SE of the ROC area of logistic regression is not reproduced |
| ROC curves, area under the curve, nested t test, nested one-way ANOVA | generated tables | equal |
| PCA | generated tables | equal, except the sign of components 2 onwards and parallel analysis (random simulation) |
| Hierarchical clustering | Prism's own sample files | every merge, cluster and distance equal (10,000+ cells) |
| K-means clustering | Prism's own sample file | Prism uses one random start, so its clusters are not reproduced; on Prism's clusters, 16 of 17 quality indices are equal (Krzanowski-Lai is not) |
| Splines (cubic, Akima, smoothing), LOWESS, smoothing and derivatives | 38 smoothing-spline curves and other generated curves | equal |
| Data manipulations (transform, normalize, remove baseline, fraction of total, prune rows, transpose, select and transform, extract and rearrange) | generated tables | every cell equal |

[docs/format/findings.md](docs/format/findings.md) has the rules found for each analysis and the full list of known differences.

## Compatibility with Prism files

- **Opening:** Refract reads the data tables, info sheets, analyses (with their stored results), graphs and layouts of `.prism` files from Prism 10 and 11, and `.pzfx` files. Graphs from a Prism file are drawn by Refract from their stored formatting.
- **Saving `.prism`:** files Refract saves open in Prism as ordinary projects. Analyses are written with Prism's own parameters, so Prism recalculates them itself when it opens the file. Formatting you change on a graph that came from Prism is written back into it where that is supported.
- **Graphs made in Refract:** 72 of the 100 graph types are saved as Prism's own graph type, so colleagues can open and edit them in Prism. Drawn side by side with Prism's rendering of the same file, the marks overlap with a median score of 0.988, where 1 means identical. By family: XY 0.998, column 0.997, survival 0.998, parts of whole 1.000, grouped 0.95, contingency 0.94, nested 0.84. The other 28 types have no Prism equivalent or are not mapped yet; they are kept in the file for Refract, and Prism keeps them when it re-saves but does not show them. **File ▸ Prism Compatibility Report** lists everything Prism will show differently before you send a file.
- **`.pzfx` files:** Refract saves changes to their data tables (values, excluded values, titles, added data sets) back into the file and leaves Prism's graphs, analyses and layouts untouched, so Prism redraws and recalculates them. Anything else made in Refract needs Save As `.prism`.
- **Statistics:** each analysis is checked value for value against Prism 11.1 on generated data sets, and against the results Prism stored in its own sample files. The known differences are where Prism uses random numbers (K-means starting points, the gap statistic, parallel analysis in PCA) and one cluster index (Krzanowski-Lai). [docs/format/findings.md](docs/format/findings.md) lists what was verified and how.
- **What Refract never does:** it does not change which app opens `.prism` and `.pzfx` files, and it does not read, modify or depend on a Prism installation.

## Install

Download from the [Releases](../../releases) page:

| System | Architecture | Package |
|---|---|---|
| macOS 14.4 or later | Apple silicon (M1 and later) | `Refract-<version>-macos-arm64.dmg` |
| macOS 14.4 or later | Intel | `Refract-<version>-macos-x86_64.dmg` |
| Windows 10 1809 or later | x64 | `Refract-<version>-windows-x64-setup.exe` |
| Debian, Ubuntu, UOS, Kylin, Deepin, Mint... | x64 / arm64 | `refract_<version>_amd64.deb` / `refract_<version>_arm64.deb` |
| Any Linux distribution | x64 / arm64 | `Refract-<version>-linux-x86_64.AppImage` / `Refract-<version>-linux-aarch64.AppImage` |

**macOS:** open the disk image and drag Refract to Applications. The app is not signed with a Developer ID yet, so macOS may refuse to open it ("damaged" or "unidentified developer"). Clear the download quarantine once in Terminal:

```bash
xattr -dr com.apple.quarantine /Applications/Refract.app
```

**Windows:** run the installer. It installs for the current user without administrator rights. The installer is not code-signed yet, so SmartScreen may warn the first time: click **More info ▸ Run anyway**. The interface is the same as on macOS, with the menus in the window and Ctrl in place of Cmd.

**Linux** needs glibc 2.28 or later on x64 (UOS 20, Kylin V10, Debian 10, Ubuntu 20.04, Fedora 29, RHEL 8 or newer) and glibc 2.31 or later on arm64 (Kylin V10 SP1, Debian 11, Ubuntu 20.04 or newer). The Linux packages use Qt 6.8 LTS, the newest Qt that runs on these systems.
- `.deb`: `sudo apt install ./refract_<version>_amd64.deb` (or open it in the system's software installer). Refract is then in the application menu, and `refract [FILE]` starts it from a terminal.
- AppImage: make it executable (`chmod +x Refract-*.AppImage`) and run it. Systems without FUSE 2 (`libfuse2`) can run it with `--appimage-extract-and-run`. `./Refract-*.AppImage install-desktop` adds it to the application menu, for your account only; `uninstall-desktop` removes it.

Refract appears in the **Open With** list (Finder, Explorer, the Linux file manager) for `.prism` and `.pzfx` files; it never makes itself their default app. To check an installation, run `/Applications/Refract.app/Contents/MacOS/Refract selftest` on macOS, `refract selftest` (or `./Refract-*.AppImage selftest`) on Linux, or `"%LOCALAPPDATA%\Programs\Refract\Refract.exe" selftest --keep %TEMP%\refract-selftest` on Windows and read `selftest.txt` in that folder (the Windows app has no console).

## Use

The user guide is in the app under **Help ▸ Refract User Guide** ([source](refract/ui/guide.md)). There is also a command line:

```bash
python -m refract inspect FILE        # tables, analyses, graphs
python -m refract export FILE OUTDIR  # every data table as CSV
python -m refract export-scripts FILE OUTDIR  # every data table as CSV with scripts for its analyses and graphs
python -m refract run SCRIPT          # run an exported script (the packaged app: Refract run SCRIPT)
python -m refract anonymize FILE OUT  # clear account names, personal fields, notes, and these fields in titles and texts (data stay)
python -m refract gui [FILE]          # the desktop app
```

## Develop

Requires Python 3.12.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```

How the file format works, and what was verified and how, is in [docs/format/findings.md](docs/format/findings.md).

## Build packages

- **macOS:** `tools/packaging/build_macos.sh` makes `dist/Refract-<version>-macos-<arch>.dmg` (ad-hoc signed; set `REFRACT_SIGN_ID` to sign and `REFRACT_NOTARY_PROFILE` to notarize). With Xcode installed it also builds the light and dark app icon.
- **Windows:** `tools\packaging\build_windows.ps1` makes `dist\Refract-<version>-windows-x64-setup.exe`, with Inno Setup 6 (unsigned; set `REFRACT_SIGNTOOL_ARGS` to sign).
- **Linux:** `tools/packaging/build_linux.sh` makes `dist/refract_<version>_<arch>.deb` and, with [appimagetool](https://github.com/AppImage/appimagetool) (`REFRACT_APPIMAGETOOL`), the AppImage. The packages need the glibc of the build system or newer; releases are built by `tools/packaging/linux_container_build.sh` in a manylinux_2_28 container (x64, glibc 2.28) and on Ubuntu 20.04 (arm64, glibc 2.31).
- The GitHub Actions workflow `.github/workflows/package.yml` builds the packages and runs their self-tests; on Windows and Linux it first runs the test suite, on Windows it saves screenshots of the app (`tools/packaging/ui_snapshots.py`) for comparing the look with macOS, and the Linux packages are installed and tested on Debian 10 and 12, Ubuntu 20.04 and 24.04, Fedora 41 and Arch (`tools/packaging/linux_check.sh`).

## License

Copyright © 2026 the Refract authors. Refract is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE). The packages also carry the licenses of the components they bundle (Qt and PySide6: LGPL-3.0; NumPy, SciPy: BSD-3-Clause; Python: PSF) in `LICENSES/`.
