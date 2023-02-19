# NFT Collections Generator

A 2023 project that generates new NFT-style images from existing NFT
collections with generative adversarial networks in PyTorch. A DCGAN produces
64x64 images, OpenCV removes noise, and an SRGAN generator upscales the result
by a factor of 4. The repository holds the generation notebook, the
presentation slides and the reference papers. The training notebooks and the
trained weights are not included.

## Pipeline

`generateNFT.ipynb` produces one image in these steps:

1. Load a trained DCGAN generator and sample a 100-dimensional noise vector.
   The generator outputs a 64x64 RGB image.
2. Denoise it with `cv2.fastNlMeansDenoisingColored`.
3. Upscale it with a trained SRGAN generator (upscale factor 4) to 256x256.
4. Make a 128x128 copy by resizing the 256x256 image with OpenCV
   (`INTER_AREA`).
5. Denoise both sizes again and save them.

Each step writes a PNG to `results/`: `1_NFT_outDCGAN.png`,
`2_NFT_outCV2.png`, `3_NFT_outSRGAN256.png`, `3_NFT_outSRGAN128.png`,
`4_NFT_final256.png` and `4_NFT_final128.png`.

### Models defined in the notebook

- **DCGAN** (class `DCGAN`). The generator is four transposed-convolution
  blocks with batch normalization and ReLU, from 1x1 to 32x32, followed by a
  transposed convolution to 64x64 and `tanh`. The discriminator is a strided
  convolution with LeakyReLU(0.2), three convolution blocks with batch
  normalization and LeakyReLU(0.2), and a final convolution with a sigmoid.
  Weights are initialized from N(0, 0.02). Training uses binary cross-entropy
  and Adam. The class defaults are batch size 128, image size 64, latent size
  100, 64 feature maps in each network, 50 epochs, learning rate 0.0002 and
  beta1 0.5. The class has a `train()` method, but the notebook does not call it.
- **SRGAN generator** (class `Generator`). A 9x9 convolution with PReLU, five
  residual blocks with 64 channels, a convolution with batch normalization, a
  skip connection from the first block, two sub-pixel (`PixelShuffle`)
  upsampling blocks of factor 2, and a final 9x9 convolution. The output is
  mapped to [0, 1]. Only the generator is in the repository. The SRGAN
  discriminator and its training losses are not.

The slides also describe DCGAN-2D, a DCGAN with one generator and two
discriminators, one for each collection, meant to blend two collections. Its
code is not in the repository.

## Contents

| Path | Contents |
| --- | --- |
| `generateNFT.ipynb` | Model definitions and the generation pipeline above. It has no saved outputs. |
| `NFT Collections Generator.pdf` | Presentation slides (27 pages). |
| `NFT Collections Generator (with notes).pdf` | The same slides with speaker notes in English and Italian. |
| `references/` | The DCGAN (arXiv 1511.06434), SRGAN (arXiv 1609.04802) and StyleGAN (arXiv 1812.04948) papers, and `NFT.html`, a list of bookmarked articles. |
| `LICENSE` | MIT licence. |

## Running it

The first cell installs `numpy`, `torch`, `torchvision`, `matplotlib`, `tqdm`,
`ipywidgets` and `opencv-python`. The notebook also imports `Pillow` (as
`PIL`).

The notebook needs files that are not in the repository:

- `models/DCGAN/<collection>/gen`: a pickled DCGAN generator.
- `models/SRGAN/<collection>/gen.pth`: an SRGAN generator state dict.
- An existing `results/` folder for the output images.

`collection` is set to `Collection2` in the notebook. The SRGAN step calls
`.cuda()` directly, so it needs a CUDA GPU as written. The notebooks do not
name a dataset or a download source.

## Results

The repository contains no generated images or logs. The slides show the
results:

- The DCGAN was trained on two collections, BAYC and EAPES, each described as
  10,000 images. Each run is reported as 1,000 epochs in about one hour. The
  slides show sample grids and generator and discriminator loss curves for
  both.
- The SRGAN was trained only on EAPES. The slides show 128x128 samples, the
  SRGAN loss curves, and each step of the pipeline on one EAPES image.
- The DCGAN-2D blending attempt did not produce blended images. The speaker
  notes say it does not work and point to StyleGAN for this task.

## Limits

- The training code, the trained weights and the dataset are not included, so
  the notebook cannot run from a fresh clone.
- `tqdm` and `matplotlib.pyplot` are used in `DCGAN.train()` but are not
  imported.
- The pipeline produces one image per run. The 128x128 output is a resize of
  the SRGAN output, not a separate model pass.
- The SRGAN step uses `torch.autograd.Variable(..., volatile=True)`, which
  current PyTorch versions ignore with a warning.

## Links

Project page: https://vincenzo.imperati.dev/projects/nft-collections-generator

## Licence

MIT. See [LICENSE](LICENSE).
