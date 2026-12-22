# AVS Pixel Perfect for ComfyUI

Preserve original image pixels during AI image editing without drawing masks. AVS Pixel Perfect helps keep backgrounds, textures, and fine details stable as you make local edits over multiple generations.

Created by [alvasafin-art](https://github.com/alvasafin-art).

![Qwen Image 2.1 Turbo portrait after five edits, without AVS Pixel Perfect on the left and with it on the right](examples/qwen-portrait.png)

*Qwen Image 2.1 Turbo after five consecutive generations. Each edit used the previous result as its input.*

## How to connect the nodes

1. Add **AVS Pixel Perfect Prepare** from **AVS → Pixel Perfect**. Connect your source image to it and send its `image` output to your image-editing workflow. Place Prepare after any resizing you want to keep.
2. Use the prepared dimensions for generation. If your workflow sets the latent size explicitly, connect Prepare’s `width` and `height` outputs to those inputs.
3. Add **AVS Pixel Perfect Restore** after **VAE Decode**. Connect the decoded RGB image to Restore’s `image` input and connect Prepare’s `frame` directly to Restore’s `frame` input. Save or preview the output of Restore. If your VAE produces RGBA, use the RGB output of **Split Image with Alpha** before Restore.

## How it works

**AVS Pixel Perfect** helps preserve backgrounds and fine details across successive local edits. The two nodes detect and blend the edited area automatically, so you can work without drawing a mask.

**Prepare** goes before the image-editing model. It repeats the outermost rows and columns until both dimensions are multiples of 32, keeping the image at its original scale. If both dimensions are already multiples of 32, Prepare sends the image through as-is. The `frame` connection carries the reference image and padding coordinates to Restore.

**Restore** goes after **VAE Decode**. It removes any added padding, uses SIFT matches to correct small shifts when it can reliably align the images, and estimates tone drift and texture differences to detect the edited area. It corrects the color near the edit boundary, blends the edge, and copies reference pixels exactly outside the detected edit and its blended edge. This restoration step also runs when Prepare adds zero padding.

Set `feather_px` in Restore to adjust the blend width. The default is **5**. Use **0** for a hard edge or a higher value for a wider blend. Above 2 megapixels, the width is measured on the downsampled change map.

The pack works with image-editing models that return a decoded RGB image at the prepared dimensions. The restored image matches the dimensions of the input to Prepare. Restore runs on the CPU.

## Continue editing the last result

Leave your original image connected to Prepare. After the first edit, turn on **`continue_from_last`**, update the prompt, and click **Queue**. Prepare automatically sends the last restored result from the same workflow to the model, and Restore uses that result as its reference. Earlier edits outside the new detected area and its blended edge are carried forward pixel for pixel.

The toggle is **off by default**. Turn it off to start the next run from the original. If there’s no stored result for the current source image, Prepare starts from that source. The saved result is temporary and clears when ComfyUI restarts. Each pass starts when you click **Queue**.

Use one Restore per Prepare. API callers can send a stable `extra_data.extra_pnginfo.workflow.id` and reuse the same Prepare node ID across runs.

Automatic detection works best for local edits. Very subtle changes can be treated as drift, and repeatedly regenerating the same area can still change its texture. For an intentional full-image change such as a global color grade, use the decoded result directly.

## Example workflows

Open a workflow in ComfyUI, choose your image in **Load Image**, and enter your edit prompt. Both fields start empty. If a model file is missing from the listed loaders, select the matching file from your installation. These workflows were checked in ComfyUI with **Nodes 2.0** enabled.

- [FLUX.2 Klein 9B Distilled](workflows/AVS-v1.1-FLUX2-Klein-9B.json)
- [FLUX.3 Klein](workflows/AVS-v1.1-FLUX3-Klein.json)
- [Qwen Image 2.1 Turbo](workflows/AVS-v1.1-Qwen-Image-2.1-Turbo.json)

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

For a controlled comparison in your own workflow, feed both branches the same prepared image and crop the same border from the branch that skips Restore. Changing the prepared dimensions can change the edit even with the same seed.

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
