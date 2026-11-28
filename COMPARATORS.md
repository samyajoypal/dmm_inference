# Comparator sources and attribution

`Compositional::mix.diri` is called from the unchanged R package version 8.5. Its package licence and authorship remain those of the CRAN distribution. The supplied R scripts only install, call and serialise it. The Gaussian-mixture and clustering methods use scikit-learn 1.7.2.

The following original repositories are public. No redistribution licence was identified in their repository metadata or available source files, so their code is not copied into this release:

| Label | Repository | Verified upstream commit | Method reference |
|---|---|---|---|
| GDMM | [rkwitt/pydm](https://github.com/rkwitt/pydm) | `d2f1af1f28121e609c69fcb2d5aebb1e9e4e5743` | Rasiwasia and Vasconcelos (2012) |
| NDMM | [riccardomiotto/py-dmm](https://github.com/riccardomiotto/py-dmm) | `ad213526a5557213de6cb71c1f16794ddde7cec6` | Miotto and Lanckriet (2012), *A Generative Context Model for Semantic Music Annotation and Retrieval* |
| VDMM | [yanzhicong/DirchletMixtureModel](https://github.com/yanzhicong/DirchletMixtureModel) | `4ce9e91e30bd0961d527c29d5ed7ffca49ecac05` | Ma et al. (2014), [Bayesian estimation of Dirichlet mixture model with variational inference](https://doi.org/10.1016/j.patcog.2014.04.002) |

For inspection of those exact upstream versions:

```bash
git clone https://github.com/rkwitt/pydm.git external/pydm
git -C external/pydm checkout d2f1af1f28121e609c69fcb2d5aebb1e9e4e5743
git clone https://github.com/riccardomiotto/py-dmm.git external/py-dmm
git -C external/py-dmm checkout ad213526a5557213de6cb71c1f16794ddde7cec6
git clone https://github.com/yanzhicong/DirchletMixtureModel.git external/DirchletMixtureModel
git -C external/DirchletMixtureModel checkout 4ce9e91e30bd0961d527c29d5ed7ffca49ecac05
```

These pristine upstream trees are not drop-in replacements for the historical Python source tree used for the reported comparison. The historical copies had import-path adaptations; the Newton implementation also had Python 3 syntax compatibility edits. The variational implementation had a fixed constructor seed of zero and an interface to retrieve the fitted parameters. Disabled printing/callbacks were also present. These adaptations pre-date the present studies; the source tree and returned parameters were not edited during the comparisons. The core update equations were retained. Upstream authors are not attributed with these local interfaces.

`configs/native_sources.json` specifies the exact SHA-256 digest of every historical source file used, including the separate historical hard-assignment DMM implementation. For exact reproduction, obtain that source tree with appropriate permission, preserve its `other_dmm_methods/` and `fmvmm/` layout, then run:

```bash
python -m pip install -r requirements-native.txt
python reproduce.py import-native --source /path/to/provided/native/source/tree
```

The importer checks every hash, copies without modification and refuses to overwrite an existing tree. A missing or different source fails before a full native comparison starts. It does not silently substitute a newer implementation. The main numerical methods and the DMM/Compositional/scikit-learn comparisons can be run without these historical sources using `--without-native`, with that omission recorded in the output.

The comparison adapters retain the native iteration budgets and returned parameters. A finite returned point, likelihood stationarity and valid common uncertainty evaluation are separate diagnostics. Common information-based intervals at a comparator estimate do not imply that its package supplies or validates those intervals.
