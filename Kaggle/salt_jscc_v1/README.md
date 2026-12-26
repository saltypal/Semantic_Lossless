# SALT-JSCC V1 on Kaggle

The notebooks fetch the code from GitHub at one fixed commit, so every account runs exactly the same code.

## Once
1. In Kaggle: **Create, Notebook, File, Import Notebook, GitHub** (or upload the file). Take `1_prepare_data.ipynb`.
2. No GPU. Internet on. Add the dataset `daehoyang/flickr2k`. **Save & Run All.**
3. When it has finished, make a private dataset from its output and share it with the other accounts.

## Then
Import `2_train.ipynb`, choose **GPU T4 x2** and Internet on, attach the pictures, set `RUN`, **Save & Run All.**

| Order | RUN | Account | Hours (estimates) |
|---|---|---|---|
| 1 | `compare_plain`, `compare_wavelet`, `compare_wide`, `compare_both` | one each | about 1.5 each |
| 2 | `base`, with `ENCODER` set to the winner | 1 | about 14, two sessions |
| 3 | `hyper` | 2 | about 1 |
| 4 | `gan` and `gan_no_hint` | 2 and 3 | about 9 each |

**Rule for order 1, fixed before the runs.** Compare the SCORE line at the end of each run.
- An option stays only if it is at least **0.1 dB** better than `compare_plain`.
- `compare_both` is chosen only if it is at least 0.05 dB better than the better single option.
- Otherwise `base` runs with `ENCODER = {}`.

A run that hits the time limit continues by itself: attach its output to the same notebook and run it again.

After changing the code: commit, run `python Kaggle/salt_jscc_v1/build.py`, commit the notebooks, push.
If the repository is private, add a read-only GitHub token as the Kaggle secret `GITHUB_TOKEN`.
