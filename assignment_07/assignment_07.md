Overview. Lecture 12 claimed you can train a denoiser without a clean image. Two noisy copies of the same scene are enough. You do that here, on frames from your own camera. Then you spend most of the exercise finding out whether the number means anything. All of it is Project 2 Part B and Part C work, on a small network.

Submit a single PDF or a Jupyter notebook (.ipynb) with your output and written answers. If you work in a notebook and want a PDF, print it from your browser. Budget about two and a half hours. Roughly six minutes of that is waiting for three short trainings.

Use an AI assistant for as much of this as you like. It won't catch a blurred reference or a network that learned nothing. Both of those run and produce output.

Before you start. You need the learning group, including the ONNX packages I added last week. Re-download pyproject.toml and uv.lock from the setup page. Then run uv sync --group learning. You also need one of your Project 2 bursts, sixteen raw frames of a scene that held still. If you haven't shot it, shoot it now. Handheld against a shelf is fine. It takes two minutes and you need it for the project anyway.

Part 1: A clean image from your burst

Work on one set of green sites from the raw mosaic. That's raw[0::2, 1::2], or whichever of the two greens your Bayer pattern puts there. Taking every other row and column leaves a half-size grayscale image. Demosaicing mixes neighboring pixels and changes the noise with them. Working on the mosaic avoids that. Subtract the black level and divide by saturation minus black, so your data runs from 0 to 1. Use the saturation level you measured in Project 1, not the WhiteLevel tag. On my phone the tag says 4095 and the sensor stops at 3567.

Load the sixteen frames of one burst and take the same green sites from each. Use your noisiest burst.
Deliverable: The number of frames, and the height and width of one half-size image.
Align every frame to the first. cv2.phaseCorrelate on a Hann-windowed pair gives the shift to a fraction of a pixel. cv2.warpAffine shifts it back. Report the median and the largest shift.
Deliverable: Those two numbers, in pixels.
Average the aligned frames. That's your clean image. Show one frame and the average side by side, same crop, full scale, somewhere with fine detail.
Deliverable: One figure.
Estimate the noise in one frame from the difference of two aligned frames, divided by the square root of two. Do it twice. Once as a standard deviation, and once as the median absolute deviation divided by 0.6745. The 0.6745 makes the second estimate match the first when the data really is Gaussian. On my burst they came out a factor of two and a half apart.
Deliverable: The two numbers, and one sentence on what their disagreement tells you about your alignment.
Build your training pair. Add two independent draws of Gaussian noise to your clean image, both at four times the robust estimate from item 4. Four times is two stops less shutter. That's sixteen times fewer photons. Report the PSNR of one noisy copy against the clean image, and say what peak you used.
Deliverable: The PSNR and the peak.
Part 2: Two ways to train

Use the stack from lecture 11. Six 3 by 3 convolution layers, 32 channels, ReLU between them. It predicts the noise, so the output is the input minus what the network produced. Train on random 64 by 64 patches from the left 70 percent of the frame. Keep the right 30 percent for scoring. Use torch.optim.Adam with a learning rate of 0.001. Adam is the step rule. It sizes each weight's step from that weight's own recent gradients, rather than moving them all by the same amount. 800 steps of batch 16 took me about two minutes per network on a laptop CPU. Start each network from a fresh initialization.

Define the network and report how many parameters it has.
Deliverable: The parameter count.
Train it the ordinary way. Input the first noisy copy, target the clean image. Plot the loss against step.
Deliverable: One loss curve.
Train a second copy the Noise2Noise way. Same input, but target the second noisy copy. Change nothing else. Plot the loss against step.
Deliverable: One loss curve.
The two losses settle at different levels. Say why. Give the number the gap should equal, then check it.
Deliverable: One sentence, the predicted number, and the measured gap.
Report PSNR against the clean image on the held-out right 30 percent, for the noisy input and for each of the two networks.
Deliverable: Three PSNR values.
Part 3: Checking the number

Train the Noise2Noise network again from a different random seed. Change nothing else. Score it the same way, then compare the gap between the two seeds with the gap you found in item 10.
Deliverable: The second score, and one sentence on which difference is larger and what that lets you claim.
Score the Noise2Noise network on eight random 128 by 128 crops of the held-out region. Then score it on five fresh noise draws of one fixed crop. Report a mean and a standard deviation for each.
Deliverable: Two mean-and-spread values.
One of those spreads is much larger. Say which, and what that means if you report a single PSNR from a single crop.
Deliverable: Two sentences.
Make a correlated noise field. Smooth Gaussian noise with a 1-pixel Gaussian, then rescale it to the standard deviation you trained at. Add it to the clean image and run the same network. Report the PSNR going in and coming out.
Deliverable: Two PSNR values.
Run the network on one real raw frame from your burst. Score it against the same clean image. It'll do much less than item 10 suggests.
Deliverable: The PSNR in and out, and two sentences on the two separate reasons it does worse.
Part 4: ONNX and timing

This is the export you'll need for Project 2 Part C, on a smaller network. Export with dynamo=True. Mark height and width free, so the file works at any image size.

Export the Noise2Noise network to ONNX and load it with onnxruntime. Run the same input through it and through PyTorch. Report the largest absolute difference.
Deliverable: That difference, and the number you think it should be compared against.
Time one forward pass at 512 by 512 through onnxruntime. Ten runs, after one warm-up run you throw away. Report the mean and the standard deviation. Say what hardware and what image size they belong to.
Deliverable: The timing with its spread, the size, and the hardware.
Part 5: Reflections

What did you learn from this assignment?
Deliverable: A brief written response.
What questions do you have for me?
Deliverable: A brief written response.
If you used AI tools, say what you used them for and how you verified the output.
Deliverable: Two sentences, or a statement that you didn't use them.