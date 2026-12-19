# AVS Pixel Perfect for ComfyUI

Preserve original image pixels during AI image editing without drawing masks. AVS Pixel Perfect helps keep backgrounds, textures, and fine details stable as you make local edits over multiple generations.

Created by [alvasafin-art](https://github.com/alvasafin-art).

![Qwen Image 2.1 Turbo portrait after five edits, without AVS Pixel Perfect on the left and with it on the right](examples/qwen-portrait.png)

*Qwen Image 2.1 Turbo after five consecutive generations. Each edit used the previous result as its input.*

## How to connect the nodes

1. Add **AVS Pixel Perfect Prepare** from **AVS → Pixel Perfect**. Connect your source image to it and send its `image` output to your image-editing workflow. Place Prepare after any resizing you want to keep.
2. Use the prepared dimensions for generation. If your workflow sets the latent size explicitly, connect Prepare’s `width` and `height` outputs to those inputs.
3. Add **AVS Pixel Perfect Restore** after **VAE Decode**. Connect the decoded RGB image to Restore’s `image` input and connect Prepare’s `frame` directly to Restore’s `frame` input. Save or preview the output of Restore. If your VAE produces RGBA, use the RGB output of **Split Image with Alpha** before Restore.
4. To make another edit, use the restored result as the next source image.

## How it works

**Prepare** repeats the outermost rows and columns until both dimensions are multiples of 32. The image inside that border stays at its working resolution.

If you bypass Prepare for a comparison, the model may receive a different number of pixels and a different latent size. That can change the generated edit, even with the same seed. For a controlled comparison, feed both branches the same prepared image and crop the same border from the branch that skips Restore.

**Restore** removes the added border and checks for small shifts between the source and the generated image. It compares the aligned images, copies original pixels into areas it detects as unchanged, and blends the edges around the edit. The result has the same dimensions as the image that entered Prepare. The restoration runs on the CPU.

The pack is model-agnostic. It works with image-editing models that accept an image and return a decoded RGB image at the prepared dimensions. The examples below use **FLUX.2 Klein 9B Distilled** and **Qwen Image 2.1 Turbo**. Automatic detection works best for local edits. Subtle edits can be mistaken for drift, so use the decoded result directly for intentional full-image changes such as a global color grade.

## Install with Git

Open a terminal in your ComfyUI installation and run:

```sh
cd custom_nodes
git clone https://github.com/alvasafin-art/ComfyUI-AVS-Pixel-Perfect.git
python -m pip install -r ComfyUI-AVS-Pixel-Perfect/requirements.txt
```

Run the install command with the Python executable used by ComfyUI. If your environment already has OpenCV with `cv2.SIFT_create`, you only need to install Numba if it is missing. Restart ComfyUI and search for **AVS Pixel Perfect** in the node menu.

## Results after five consecutive edits

Each comparison shows the final outputs after five generations. Each generation used the previous output in its own branch. The left side is the model output without AVS Pixel Perfect. The right side uses Restore at every step. Within each model pair, the prompt sequence, seed, and working dimensions matched. These comparisons show how background and texture drift accumulate across edits. The model can still miss an edit or apply it to the wrong object.

### Qwen Image 2.1 Turbo

**Portrait detail**

![Detail of the Qwen portrait after five edits](examples/qwen-portrait-detail.png)

**Still life**

![Qwen still life with and without AVS Pixel Perfect](examples/qwen-still-life.png)

**Landscape** · [Detail crop](examples/qwen-landscape-detail.png)

![Qwen landscape with and without AVS Pixel Perfect](examples/qwen-landscape.png)

### FLUX.2 Klein 9B Distilled

**Portrait** · [Detail crop](examples/flux-portrait-detail.png)

![FLUX portrait with and without AVS Pixel Perfect](examples/flux-portrait.png)

**Still life**

![FLUX still life with and without AVS Pixel Perfect](examples/flux-still-life.png)

**Landscape** · [Detail crop](examples/flux-landscape-detail.png)

![FLUX landscape with and without AVS Pixel Perfect](examples/flux-landscape.png)

Example source photos: [portrait by long_phung](https://pixabay.com/photos/8344939/), [still life by josealbafotos](https://pixabay.com/photos/1085001/), and [landscape by mbll](https://pixabay.com/photos/1934897/). Built with Codex.

The restoration algorithm was adapted from [Layka](https://github.com/alvasafin-art/Layka). The [MIT license](LICENSE) preserves the copyright notices from the upstream project.
