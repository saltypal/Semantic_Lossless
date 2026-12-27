# SALT-JSCC V1 on Kaggle

The notebooks fetch the code from GitHub at one fixed commit, so every account runs exactly the same code.

## Once
1. In Kaggle: **Create, Notebook, File, Import Notebook, GitHub** (or upload the file). Take `1_prepare_data.ipynb`.
2. No GPU. Internet on. Add the dataset `daehoyang/flickr2k`. **Save & Run All.**
3. When it has finished, make a private dataset from its output and share it with the other accounts.

## Then
Import `2_train.ipynb`, choose **GPU T4 x2** and Internet on, attach the pictures, set `RUN`, **Save & Run All.**

| Order | RUN | What it does |
|---|---|---|
| 1 | `base` | Our Swin. `ENCODER` holds its options: `wavelet`, `even`, `mod`, `blocks` |
| 1 | `search` | Hardware search: 8 light encoder designs (successive halving), judged on quality and speed |
| 2 | `gan` | The GAN on a finished Swin |
| 3 | `joint` | The Swin and the GAN together |

A run that hits the time limit continues by itself: attach its output to the same notebook and run it again.

After changing the code: commit, run `python Kaggle/salt_jscc_v1/build.py`, commit the notebooks, push.
If the repository is private, add a read-only GitHub token as the Kaggle secret `GITHUB_TOKEN`.
