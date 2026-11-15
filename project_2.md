# Project 2: An Image Signal Processor From Raw
- Four weeks.
- 15% of the course grade.
- Submit a single PDF containing the report, the statement, and your repository URL, plus a link to a short demo video.
- Individual. Talking with classmates is encouraged. The submission has to be your own work, on the same camera you characterized in Project 1.

In Project 1 you measured a camera. In Project 2 you build the thing that sits inside it. You already have every constant the pipeline needs, with an uncertainty on each one: the black level, the lens shading field, the white balance gains, the color correction matrix, the conversion gain and the read noise.

Your phone runs this same pipeline in a few milliseconds on every photograph you take, and its version was tuned by a team with a much larger budget than you have. Yours will be slower and in some ways worse. Find out which ways and by how much. You'll also measure what each stage contributes, train a denoiser on noise you characterized yourself, and check whether any of it helps a detector that looks at the picture instead of a person.

## What you already have, and what you still need to capture

Project 1 gave you the calibration but no content. A flat field and a color chart tell your pipeline how to correct an image, but neither one is a photograph anyone wants. So there are new captures this time. Take them in the first week.

You reuse these from Project 1 directly: the black level and saturation value, the flat field for lens shading, the white balance gains and color correction matrix from the ColorChecker, and the conversion gain and read noise that define your noise model. If any of them came out poorly, recapture now. A bad shading field makes the pipeline wrong everywhere in the frame, and the output still looks plausible.

**New capture 1, a burst.** Put the camera on a tripod or wedge it against something solid, frame a static scene with real detail in it, and take at least sixteen raw frames without touching it. Nothing in the scene can move, so no leaves, no screens, no people. Do this at two or three ISO settings across your camera's range, including one high enough to be visibly noisy. Both of your ground truths come from these bursts.

**New capture 2, a detail scene.** One well-exposed raw frame at base ISO of something with fine, high-contrast structure and at least one strongly saturated color. Brickwork, a bookshelf, printed text, fabric, foliage against sky. Demosaicing artifacts show up on edges and in saturated color. A scene of smooth walls will tell you every method is equally good.

**New capture 3, scenes for the detector.** Ten to twenty everyday scenes with common objects that an off-the-shelf detector knows: people, cars, chairs, bottles, cups, laptops, dogs. Capture each as raw and as the phone's own JPEG at the same moment. Most raw apps will save both from one shutter press, and you want to check that yours does before you shoot twenty scenes. Include some hard ones: dim, backlit, or high ISO. On an easy photograph the detector gives you the same answer no matter what you do to it.

## Where ground truth comes from

Almost every number in this project is a comparison, so you have to decide what to compare against. You'll use two constructions, and both come out of your own camera rather than a simulation.

**For denoising, average the burst.** Noise falls as the square root of the number of frames averaged, so the mean of sixteen aligned frames of a static scene has a quarter of the noise of any one of them, and sixty-four has an eighth. That average is your clean reference and any single frame from the same burst is your noisy input. The pair is real: same scene, same lens, same sensor, same illumination, same exposure. Report the residual noise left in your reference and say why it's small enough to serve. It isn't zero, so put a number on it.

**For demosaicing, build a mosaic you know the answer to.** You can't score a demosaicing algorithm against a demosaiced image, because that reference was interpolated too. Instead take each 2 by 2 block of the raw mosaic to a single pixel, using the red site, the mean of the two green sites, and the blue site. Every pixel of the quarter resolution image you get has all three colors and not one of them was invented. Re-mosaic it, demosaic that with each method, and compare against the original. It's the same construction Exercise 4 used to read the color chart.

**Build it from the averaged burst, not from a single frame.** A single raw frame carries the sensor's noise in every pixel, and the two demosaicing methods don't treat noise the same way. Malvar, He and Cutler amplifies it and bilinear suppresses it, so against a single-frame reference you'll measure MHC as the worse of the two. That's backwards. I ran into this working Exercise 5 and spent a while looking for a bug before I believed the number, and items 15 and 16 there cover why. You already have the burst, so average it first and run the 2 by 2 construction on the average. It costs nothing, keeps full resolution, and puts the noise far enough below the interpolation error that the comparison measures what you want.

## What to build

Three parts. We cover the material in this order and the pace section follows it.

**Part A: the classical pipeline.** Raw file in, displayable image out, every stage written by you.

- Black level subtraction, saturation handling, and defective pixel correction. Find your camera's hot and stuck pixels from a dark frame rather than assuming it has none.
- Lens shading correction from your Project 1 flat field, applied per Bayer channel rather than as one gray correction.
- White balance, applied before demosaicing, and an explanation in the report of why that order isn't arbitrary.
- Demosaicing, implemented twice: bilinear, and the gradient-corrected method of Malvar, He and Cutler. Both from scratch. That's Exercise 5, and it's the core of Part A.
- Denoising with at least one classical edge-aware method: bilateral, guided, or non-local means.
- Color correction with your measured matrix, then a tone curve, then sharpening by unsharp masking.

Then take it apart. Move one stage to the wrong place in the chain, or remove it, and measure what that costs in PSNR against your ground truth. Do that for at least three stages and report a table. In lecture 7 we saw that skipping the black level costs more than every demosaicing improvement put together. Find out whether that holds for your camera, and find at least one stage whose cost surprises you. Lectures 5, 6, 7 and 8.

**Part B: the learned stage.** Replace the denoiser with one you train.

- Generate training pairs synthetically. Take clean images and add noise according to the Poisson-Gaussian model you fitted in Project 1, at the gain and read noise you measured. Say how many pairs, at what noise levels, and where the clean images came from.
- Train a small image-to-image network. A compact U-Net or a DnCNN-style stack of convolutions is plenty. This isn't a competition for parameter count, and I'd rather see a model you can explain.
- Evaluate on the real held-out burst pairs, not on more synthetic data. Report PSNR, SSIM, and one perceptual metric, for the noisy input, the classical denoiser, and the learned model, at matched noise levels.
- Find where it fails. Learned denoisers invent texture that wasn't in the scene, and they fall apart when the test noise doesn't match the training noise. Show at least one crop where yours fabricates detail or erases real detail, and say how you knew which it was.

I'm grading the comparison against the classical method rather than the training. If your learned model loses to non-local means, say so and diagnose why. That earns more credit than a winning number you can't account for. Lectures 10, 11 and 12.

**Part C: deployment, and what a machine needs.**

- Export the learned stage to ONNX and run it outside PyTorch, with onnxruntime. Report per-frame latency on CPU at a stated image size, as a mean over repeated runs with a spread, after throwing away the first run. If you have a GPU, your own or PSU's Orca cluster, report that too. If you don't, say so and report CPU only.
- Report the end-to-end time of the whole pipeline on one full resolution frame, and say which stage dominates. Compare that against the few milliseconds your phone takes, and account for the gap.
- Run a pretrained detector on three versions of each scene from capture 3: your pipeline's output, the phone's JPEG, and a minimally processed raw path, meaning black level, shading, white balance, demosaic and nothing else. At a fixed confidence threshold, report how many objects are detected, the mean confidence, and how far your output agrees with the phone's. Say plainly what you're using as a reference and why that's defensible, because none of the three is ground truth.
- Which stages of a display pipeline help a detector, which are neutral, and which actively hurt? In lecture 7 I argued that a machine wants a different pipeline than a person does. See whether your data supports that.

## What to hand in

1. **A public GitHub repository** with a README stating the problem, the method, a results table, and a one-command reproduction; tests for your core functions; and a commit history that shows four weeks of work. A test that a demosaicing routine reproduces a known constant image exactly, or that your pipeline is idempotent where it should be, catches real bugs and takes five minutes to write.
2. **A report, 3 to 5 pages.** Every number says what it was measured against and carries an uncertainty. Include the stage ablation table, the classical against learned comparison, the latency figures, the detector results, and at least three image crops that show something a number can't.
3. **A one-page decisions-and-verification statement.** What did you decide and what did you reject? Which AI tools did you use and for what? How did you check the result? Tests you wrote, outputs compared against a known case, failure modes you actually found. What are you still unsure about? I grade this on the honesty and depth of your verification, not on how little AI you used.
4. **A results2.json** in your repository, following results2.template.json, which is attached to this page. Same rules as Project 1. Every measured entry is a [value, uncertainty] pair, null for anything you didn't measure, and no invented uncertainties.
5. **A demo video, 2 to 4 minutes.** Show the pipeline running on a raw file and the output appearing, show the before and after of at least one stage, and say one thing you learned that isn't in the report. A screen recording is fine. There's a gradio front end in your environment if you want one, and it's a reasonable thing to put on a resume, but a command line and a terminal is an acceptable demo.
6. **One resume line**, written by you. Here's a pattern that works: "Implemented a full raw-to-RGB image signal processor with classical and learned denoising stages, trained on a measured sensor noise model, deployed through ONNX with quantified latency and image-quality gains."
Submit items 2, 3 and 6 as a single PDF, with the repository URL and the video link on the first page.

Grading, 30 points
Project 2 grading criteria, 30 points total.

| Criterion | Points |
|---|---:|
| Correctness and evaluation rigor: right method, honest comparison against stated ground truth, uncertainty on every number | 9 |
| Engineering quality: tests, reproducibility, code structure, data handling | 6 |
| Runnable artifact, demo video, and measured performance | 5 |
| Documentation and communication: README and report | 4 |
| Verification and failure analysis: the decisions-and-verification statement | 3 |
| Ambition and originality beyond the specification | 3 |

**How this gets graded.** I use AI assistance to work through submissions, and I read and decide every grade myself. That has the same consequence it had in Project 1, and it matters more here, because this project is full of numbers that are easy to produce and hard to justify. "My learned denoiser improved PSNR" earns nothing. "My learned denoiser gained 2.1 dB over non-local means at ISO 1600 but lost 0.4 dB at ISO 100, because I trained only at high noise levels, and here is the crop where it smoothed real fabric texture into nothing" is worth full marks.

**The ambition points are worth going after.** Any one of these is a real result, and most of them reuse code you've already written. Train a joint demosaic and denoise network and compare it against doing the two stages separately, which is the direction the field actually went. Use two frames of the same burst as a Noise2Noise pair, train with no clean target at all, and show it matches the supervised model. Quantize the exported model to eight bits and report what it costs in PSNR and gains in latency. Run the ultra wide camera through the same pipeline with its own calibration and report what changes. Replace the global tone curve with a local one and defend the result, which has no ground truth and so has to be argued rather than measured.

# Pace
Budget about 6 hours a week. Each week you can finish the part we just covered. The weeks below are weeks of the project, not weeks of the term, and the dates are on Canvas.

- **Week 1.** Bursts and scenes captured. Classical pipeline through demosaicing, both methods, scored against the re-mosaicked ground truth built from the averaged burst. Exercise 5 is this part, so it's graded separately and it's the foundation for the rest.
- **Week 2.** Pipeline finished through tone curve and sharpening. Stage ablation table done. Environment updated for PyTorch, training pairs generated from your noise model.
- **Week 3.** Denoiser trained and evaluated against the classical method on real pairs. Export and latency.
- **Week 4.** Detector comparison, report, statement, video.

Weeks 2 and 3 are the heaviest. Capturing the bursts in week 1 is what makes the rest possible, and they take about twenty minutes.

## What you need
- The same camera as Project 1. Every calibration constant you're about to use was measured on it, and on one of its cameras specifically. The lens_id assertion from the Project 1 page still applies.
- A tripod or a solid surface. The burst needs sixteen frames of a scene that doesn't move. A phone propped against a book works. This is the one capture where handheld won't do, because the whole construction depends on the frames being of the same thing.
- A raw app that also saves JPEG, for the detector comparison. Confirm this in week 1.
- PyTorch and the rest of the learning group, which is the addition to your environment for this project: uv sync --group learning. The --group learning is part of the command from now on. A bare uv sync will remove PyTorch again, which is uv working correctly and won't look like it. That group also carries onnxruntime for Part C and torchmetrics for the perceptual metric in Part B.
- Somewhere to train. A laptop CPU is enough for a small denoiser on small crops, and if you size the model so a training run finishes in under an hour you'll iterate more and learn more. PSU's Orca cluster is free and is there if you want a GPU.

## A note on what counts as better

In Project 1 a number was right or wrong against a physical quantity. Here almost every number is a comparison, and comparisons can be arranged. A denoiser that blurs everything scores well on PSNR. A model tested on data from the same generator it trained on will beat anything and mean nothing.

Say what every number was measured against. Look at the images at full resolution, and include the crop that disagrees with your metric. When a result comes out better than you expected, check the measurement before you write it up.