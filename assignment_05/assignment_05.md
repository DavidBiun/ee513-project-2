# Assignment 05

Overview. 
This week you'll write the two demosaicing algorithms from lecture 7 and find out what the second one is worth. Bilinear interpolation treats each color plane as a separate image and fills in the gaps from its own neighbors. Malvar, He and Cutler add one correction term, built from the channel that was measured at that pixel. Their argument is that fine detail is mostly brightness, and brightness is shared between the channels. It's still one fixed linear filter, so it costs nothing extra when it runs.

Most of the thinking this week is in what you compare against. A demosaiced image can't be the ground truth for a demosaicing algorithm, so the first few items build a reference that can.

Submit either a single PDF or a Jupyter notebook (.ipynb) with your figures and written answers. If you work in a notebook and submit a PDF, printing to PDF from a browser is the export path that always works. This one is short. Budget about two and a half hours, and there's no photography at all. You'll reuse a raw file you already have. Exam 1 and Project 1 are both close, and the code you write here is the core of Project 2, so I don't think of this as a detour.

There are more numbered items here than in the last few assignments, but there isn't more work. I've split the multi-part questions so that each one asks for a single thing. That makes it easier for me to grade and easier for you to see that you've answered everything.

I encourage you to use an AI assistant for whatever isn't clear. It's good at explaining why a Laplacian of the measured channel helps, and at turning the eight-case table from lecture into array slicing. It's least reliable when you ask it whether your result is right, which is why item 10 has you check your implementation against one that already works instead of against your own judgment.

Which file to use. Pick a raw capture you already have with fine, high-contrast detail somewhere in it. The checkerboard from Exercise 2 is good, and so is the slanted-edge target, or any ordinary photograph of brickwork, printed text, or foliage. Some saturated color helps too. A capture of a blank wall will tell you that both methods are excellent, which is true and useless. Use the same file for every item so the numbers compare.

## Part 1: A reference you can trust

1. Read the CFA pattern from your file rather than assuming it is RGGB. Phones differ, and a rotated pattern will swap your red and blue channels without giving you any other sign that something is wrong. If yours isn't RGGB, offset the mosaic by one row, one column, or both so that the top left site is red.
Deliverable: One line giving your CFA pattern and the offset you used.

2. Build a ground truth image from the mosaic. Subtract the black level, divide by the span from black up to saturation, and then take each 2 by 2 block to one pixel of a quarter resolution image, using the red site, the mean of the two green sites, and the blue site. Every pixel of that image has all three colors and none of them was interpolated.
Deliverable: The reference image, displayed.

3. Mosaic the reference back down, so that you have a Bayer image whose correct answer you know exactly. Then confirm the round trip: re-reading the mosaic's sampled sites has to return the reference values unchanged.
Deliverable: The round-trip assertion, passing.

4. Explain why you couldn't have used a demosaiced version of the same capture as your reference instead.
Deliverable: Two or three sentences.

5. Say what the quarter resolution construction costs you.
Deliverable: One or two sentences.

## Part 2: Two algorithms

6. Implement bilinear demosaicing yourself. Interpolate each channel from its own measured neighbors, and take care at the frame border, where a pixel has fewer neighbors than it does in the middle.
Deliverable: Your code.

7. Implement Malvar, He and Cutler yourself. Start from bilinear and add the correction term for each of the eight cases in the lecture 7 table. Write it as fixed linear filters, with no branching and no per-pixel decisions, because that's the property that makes it cheap.
Deliverable: Your code.


8. The eight cases need only four filter patterns between them, because two of them are each other rotated by ninety degrees. Print the four you used.
Deliverable: Four arrays.

9. Show what the two algorithms produced, next to the reference.
Deliverable: One figure with three panels.

10. Check both of your implementations against the reference ones in make_figures.py from the lecture 7 slides, which are bilinear_demosaic and mhc_demosaic. That file imports psu_imaging.py, so both need to be on your path; both are on Canvas in the Slides folder. They assume an RGGB mosaic, so feed them the aligned version from item 1.
Deliverable: The largest absolute difference between your output and theirs, for each of the two methods.

11. If either difference is larger than floating point rounding, find out why before you go on. A disagreement at the border is a different problem from a disagreement in the middle, and it's worth separating the two.
Deliverable: One sentence on what caused it, or a statement that there was no disagreement.

12. Both reference implementations leave the measured sites exactly as they found them. That's a property worth testing rather than trusting, and your own code should have it too.
Deliverable: A check that the measured sites come back unchanged, for both of your implementations.

## Part 3: What the correction is worth

Don't be alarmed if the first comparison doesn't rank the two methods the way lecture 7 did. That's a real effect and not a bug in your code. Items 15 and 16 below examine this, so work through them before you go hunting.

13. Report PSNR against your reference for both methods, over the whole frame, and then again over the middle of the frame only, with a margin of a few pixels excluded on every side. State the peak value you used in the caption.
Deliverable: A small table of four PSNR values.

14. Say what the border exclusion changed, and why.
Deliverable: One or two sentences.

15. Your reference came out of a single raw frame, so it carries the sensor's noise in every pixel, and the two algorithms don't treat noise the same way. Box-average your reference down by another factor of two, which halves the noise standard deviation, mosaic that down, and run both methods again.
Deliverable: Two more PSNR values, for bilinear and for Malvar, He and Cutler on the quieter reference.

16. Compare the gap between the two methods before and after, and explain what changed. Adding up the squares of the weights in your filters will tell you most of it.
Deliverable: Two or three sentences.

17. Now look at the images instead of the numbers. Find a near-vertical or near-horizontal edge and show a magnified crop of it from both methods and from the reference, along with the absolute error for each.
Deliverable: One figure of magnified crops with their error maps.

18. Find somewhere the gradient correction doesn't help, or makes things worse, and show it the same way. There's always somewhere.
Deliverable: One figure of magnified crops with their error maps.

19. Name the artifacts you found in the last two figures, and say what kind of image content produced each one.
Deliverable: Two or three sentences.

Part 4: Reflections

20. What did you learn from this assignment?
Deliverable: A brief written response.

21. What questions do you have for me?
Deliverable: A brief written response.

22. You may use AI tools without limit on this assignment. If you used them, say what you used them for and how you verified the output. Item 10 is the model for that verification. Two implementations of the same published algorithm either agree to floating point or one of them is wrong, and that's a much stronger check than looking at the picture and deciding it seems fine.
Deliverable: Two sentences, or a statement that you didn't use them.