# Assignment 06
## Part 1: Tensors and layout

1. Import torch and print its version, then report which device you'll be computing on. Check for CUDA and for Apple's MPS backend, and fall back to CPU. CPU is fine for everything in this course. If you land on MPS, note that it doesn't support float64 at all, so an array left at NumPy's default type will raise rather than run slowly.
Deliverable: The printed version and device.
2. Load an image you already have, as a NumPy array in the usual height by width by channel layout, and convert it to a float32 tensor in PyTorch's batch, channel, height, width layout. Print the shape at each step. This is the conversion that causes the most trouble later, because an image in the wrong layout still runs and still produces a picture.
Deliverable: The two shapes, printed.
3. Convert the tensor back to a NumPy array in the original layout and assert that it equals what you started with.
Deliverable: The assertion, passing.

## Part 2: Autograd and a training loop

4. Pick a scalar function of one variable whose derivative you can work out on paper. Evaluate the derivative at a point with autograd, and evaluate your own expression at the same point.
Deliverable: Both values and the difference between them.
5. Generate twenty noisy points on a straight line, then fit the slope and intercept by gradient descent, writing the loop yourself with an optimizer and a loss. Fit the same data with np.linalg.lstsq.
Deliverable: Both pairs of coefficients, and how far apart they are.
6. Plot the loss against iteration for that fit.
Deliverable: One figure.
7. Raise the learning rate until the fit stops converging, and say what the loss curve does when it fails.
Deliverable: The learning rate where it broke, and one sentence.

## Part 3: Layers on an image

Two things about nn.Conv2d before you start item 8, because otherwise it fails for reasons that have nothing to do with what the item is testing. Pass groups equal to your channel count, or it will mix the three channels when the scipy call does not. And it computes cross correlation rather than convolution, as does scipy.ndimage.correlate, so neither one flips the kernel and you don't have to flip it either.

8. Build a nn.Conv2d whose weights you set by hand to a 5 by 5 Gaussian kernel, with no bias, and apply it to your image from item 2. Apply the same kernel with scipy.ndimage.correlate or cv2.filter2D. Match the padding and the border handling between the two.
Deliverable: The largest absolute difference between the two results, and the value of np.finfo(np.float32).eps to compare it against.
9. If that difference is larger than floating point rounding, find out why before you go on. In float32 rounding is around 1e-7, not the 1e-16 you may be used to, so set your expectation there. Padding and border convention are the usual causes, and PyTorch's default is zero padding. Separate the border from the interior before you conclude anything, because they fail for different reasons.
Deliverable: One sentence on what caused it, or a statement that there was no disagreement.
10. Define a small convolutional network as an nn.Module, three or four layers, and print its total number of parameters. Then work out by hand how many parameters one of those layers has, and check that your arithmetic agrees with what PyTorch reports for that layer.
Deliverable: The total, and your arithmetic for one layer.
11. Add Gaussian noise to your image, then train your network to predict the clean image from the noisy one. One image is enough and it will overfit, which is fine here. Plot the loss.
Deliverable: One loss curve.
12. Report PSNR of the noisy image and of your network's output, both against the clean original, and state the peak value you used.
Deliverable: Two PSNR values.
13. Your network saw one image and one noise draw, several hundred times. Say what that means for the number you just reported, and what you'd expect on a fresh noise draw of the same image.
Deliverable: Two or three sentences.

## Part 4: Reflections

14. What did you learn from this assignment?
Deliverable: A brief written response.
15. What questions do you have for me?
Deliverable: A brief written response.
16. If you used AI tools, say what you used them for and how you verified the output.
Deliverable: Two sentences, or a statement that you didn't use them.