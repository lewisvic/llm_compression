Compression and Mechanistic Intervention

How targeted model compression leads to compute multipliers
TL;DR

Mechanistic intervention lets LLMs inspect the internals of trained networks, understand what they compute, and change them. In this post we use it for compression: shrinking trained models towards a chosen goal (fewer parameters, less memory, faster decoding) while keeping their capability.

Compressing a trained model unlocks several compute multipliers, for training as well as inference. Unlike quantisation, the type of compression we demonstrate is done with downstream tasks in mind. This results in models that need less memory, decode faster, and bring more capability into a smaller NVLink domain.

We explain these ideas on ARC-AGI-1, a benchmark of visual puzzles. We start from a 19-million-parameter transformer trained on it, and through mechanistic intervention, cut its parameter count by 62×, turning it into a neuro-symbolic network of 305 thousand parameters that scores 74.38% on the public evaluation set. No published model under 10 million parameters that we know of scores higher.

By and large, this process works by approximation, pruning, and by recovering circuits inside the trained network, and replacing them with their exact symbolic analogues.

This method of shrinking a network far outperforms plain KL distillation. In a simple experiment, distilling the trained transformer into a smaller one of about 300K parameters scored only 3.62%.

We also applied these techniques to more general models, such as Qwen4-35B-A3B. First, we compressed it for size: the result has 14.2× fewer parameters and uses nearly 4× less HBM. Then we compressed it for speed: the result decodes over 2× faster. Both models stay within 5% of the original on LiveBench and MMLU-Pro.
Compression by mechanistic intervention

In our last post we introduced mechanistic intervention: a set of techniques through which one can inspect the internals of neural networks, understand what they compute, and “operate” on them.

This post is about one use of these techniques: compression. Taking trained networks and shrinking them, by removing some of their parts and rewriting others in a more compact form.
Compute multipliers

Why compress a model at all? Because compute is scarce, for training and for inference alike. A compressed model does the same work with less of it, which makes compression a compute multiplier.

The multiplier depends on what we compress for. A model that uses less high-bandwidth memory (HBM) can be served from a single NVLink domain, or fit into a smaller GPU without being quantised (quantisation affects accuracy). A model that decodes faster does more on the same hardware, which is useful in serving, but also in post-training (rollout generation). Similarly, models that prefill faster are useful for pre-training, and so on.

There are also purely scientific reasons. It is intriguing to ask what the information-theoretic bound is on compressing models of a given size down to their minimum description length. A shorter description also gives a tighter PAC-Bayes generalisation bound. What is the least amount of information needed to encode an intelligent model?
Measuring intelligence density on ARC-AGI

In this blog post we explore the use of these techniques for the purpose of constructing cognitive cores: small reasoning-only models that keep most of a large model's ability, and so have higher intelligence density (capability per parameter).

We demonstrate this on ARC-AGI-1, a benchmark of visual puzzles. Each puzzle consists of a few example pairs of coloured grids, an input and its output. The solver is then given a new input grid, and must produce the matching output (much like an IQ test). You can find the code for our ARC model on GitHub.
Fig. 01Our models beat all prior work in terms of number of parameters. Up and to the left is better intelligence density. The blue line is the best previously known Pareto frontier.1
The experiment
Training the original network
Fig. 02A puzzle from ARC-AGI-1's public training set. In each example the shape moves down one cell and turns red. Given the test input, the solver must produce the answer.

We started from a 19M-parameter Looped mdlARC, Mithil Vakde's excellently designed looped transformer for ARC, which took second place in the recent ARC Prize 2026 Paper Awards.2 Like most ARC recipes, we used transductive training: the network trains on the example pairs of the evaluation puzzles, but never on their answers, of course.3

Looped mdlARC is an autoregressive transformer. It receives the puzzle as a sequence of tokens (ten colours and four punctuation marks) and outputs the answer one cell per token. The configuration we chose for this research has eight attention + FFN blocks, where the middle four are looped six times.

After 505 epochs of training on eight GPUs, the 19M-parameter transformer scored 83.88% pass@2 on ARC-AGI-1's public evaluation set.
Neuro-symbolic hybrids

When ARC was released in 2019, François Chollet suggested it could be solved by deep learning models guiding a discrete program search: a hybrid of learned intuition and exact programs. We arrive at that kind of hybrid from the other direction. We start from a network that is entirely learned. Then we “operate” on it, trying to understand its parts, and iteratively replace them with symbolic code, representing the computation those parts had learned.
Experimental setup

To avoid overfitting in this iterative process, we made sure to hide the evaluation puzzles from the agents involved, nor could they see our transformer's answers to them, of course. Instead, we iterated on a devset of 780 ARC puzzles and 400 RE-ARC puzzle families, with another 320 puzzles held out for validation. In each round, the LLMs inspected the network's internals on development puzzles, added probes, developed interesting interpretability techniques, proposed edits, and tested them on the held-out validation set. We detail the results below.
Why not just train a small model?

Before describing how we shrank the model, it is worth asking whether any of it is necessary. One could train a small model directly, or distil the large one into a small one.

Training a small model directly. As we show in the above figure, the best published model below a million parameters scores merely 41.5%, whereas our 305K-parameter model scores 74.38%.

Distilling the large model. What about distilling a large model into a small one? In this case, we took our 19M-parameter transformer, and trained a smaller mdlARC transformer, with 300K parameters, by direct KL distillation on the larger model's log-probabilities, on the same 780 ARC puzzles and 400 RE-ARC puzzle families that we used for shrinking. By the end of training, the student's top choice matched the original's on 94% of symbols. However, on ARC-AGI-1, it scored a measly 3.62%. (This is, in part, likely explained through the lottery ticket hypothesis.)
Fig. 03The distilled model gets 94% of the symbols right, but only 14 of the 320 grids. Our 300K model gets 119 grids right, one more than the original. These are the 320 held-out validation puzzles. In the puzzle at the bottom, the grey line should continue through the cyan band. The distilled model copies the input instead.
Step 1
Pruning the FFNs

We started with pruning. Three quarters of the parameters were in the feed-forward layers, so that's where we looked first.

We ran the model on dev puzzles and measured how much each unit contributes to its layer's output. It turns out that in the first two blocks, a handful of units produce nearly all of that output. So we kept the top 16 units in the first block and the top 240 in the second, and deleted the rest. This removed 3.2 million parameters, and the score moved from 83.88% to 84.13% (which is a single task and well within the noise).
Step 2
Applying Approximation Theory

For this step we wanted to try using the machinery of polynomial approximation theory (a staple of theoretical computer science). The four FFN layers outside the loop (blocks 0, 1, 6 and 7) are nearly linear in their input. Their activation, SiLU, splits exactly into a linear term and a symmetric bump:
SiLU⁡(z)=z2+z2tanh⁡z2SiLU(z)=2z​+2z​tanh2z​

mdlARC's FFN is gated, that is, each unit multiplies a value vv by SiLU⁡(g)SiLU(g) of a gate gg. The bump is even and smooth, so over the range of inputs these units actually see, a degree-four Chebyshev polynomial with no cubic term follows SiLU closely.
Fig. 04SiLU and its degree-four Chebyshev fit. Within the fitted range the error is at most 0.05. Inputs are scaled and clamped to stay in that range.

So we replaced each of these four layers with two small pieces: a low-rank linear map, and a few polynomial units, each computing
v⋅(c0+c1t+c2T2(t)+c4T4(t))v⋅(c0​+c1​t+c2​T2​(t)+c4​T4​(t))

where vv is the unit's value, tt its scaled gate, and TnTn​ the Chebyshev polynomials.4 A few dozen such units per layer were enough (the first block needed none).

This shrank the model from 15.7M parameters to 11.9M, and the score went from 84.13% to 82.38%.
Step 3
Sparsifying the FFNs inside the loop

Next came sparsification. The four FFN layers inside the loop held 7.1 million parameters, and the methods of steps 1 and 2 didn't apply to them: their units were all in use, so they couldn't be pruned, and they were far from linear, so a few polynomial units couldn't replace them.

So we kept every unit and removed about 94% of the individual weights instead. We then trained the remaining weights for 500 steps to match the original model's activations and outputs.5 This took the four layers from 7.1 million parameters to 0.5 million, and the score from 82.38% to 76.88%.
Step 4
An exact rank-14 factorisation, and SVD

Next, we shrank the attention layer of the first block without changing any of its outputs. An attention layer begins by mapping each token linearly to a query, a key and a value. In the first block, these three maps together form a single matrix W∈R1152×384W∈R1152×384.

Theoretically, WW could act on any vector in R384R384. But in our case, it never has to. The first block comes straight after the embedding table, so its input at every position is one of only 14 vectors: the token embeddings x1,…,x14x1​,…,x14​ (ten colours and four punctuation marks). All that matters about WW is the 14 products WxiWxi​.

Let E∈R384×14E∈R384×14 have the embeddings as its columns, and let E+E+ be its pseudo-inverse. Since EE+xi=xiEE+xi​=xi​ for every token, we have
Wxi=(WE)(E+xi)=BAxi,B=WE∈R1152×14,A=E+∈R14×384Wxi​=(WE)(E+xi​)=BAxi​,B=WE∈R1152×14,A=E+∈R14×384

So we stored the two thin matrices AA and BB in place of WW: about 20 times fewer weights, with identical outputs.6

The other early attention matrices don't have this exact structure, but their inputs still span few directions in practice. We factorised them with an SVD weighted by the activations they see on dev puzzles, and kept only the leading directions. Together, this shrank the model from 5.3M parameters to 4.3M, and the score went from 76.88% to 77.50%.

We then briefly retrained the FFNs inside the loop and the last block's output layers on the pixels the model got wrong, with all attention weights frozen.5 This brought the score to 78.50%.
Step 5
Attention as a histogram over tokens

The same observation simplifies the first block's attention heads. At position tt, a head outputs ∑jαtjvj∑j​αtj​vj​, where αtjαtj​ are its attention weights and vjvj​ is the value vector of position jj. In the first block, vjvj​ depends only on which token sjsj​ sits at position jj, so it is one of 14 fixed vectors u1,…,u14u1​,…,u14​. Grouping the sum by token:
∑jαtjvj=∑s=114(∑j: sj=sαtj)usj∑​αtj​vj​=s=1∑14​(j:sj​=s∑​αtj​)us​

So the head only needs its total attention weight on each of the 14 tokens (a 14-bin histogram) and the 14 precomputed vectors usus​. We stored those vectors directly, in place of the value map. This obviously did not change the network's output at all, so the benchmark scores remained the same.
Fig. 05Summing over the twelve cells or over the four colour bins gives the same output. The numbers in this plot are illustrative.
Step 6
Permutation codes for attention

By now the model had about four million parameters, most of them in the attention matrices inside the loop. We compressed these with permutation codes, a classical kind of vector quantisation in which the codebook consists of a few template vectors together with all of their signed permutations. Each row of a weight matrix was cut into groups of 16 weights, and all the groups shared a codebook of 1,024 templates, each a vector of 16 values. Each group was stored as two integers: the index of its template, and an encoding of a pair (π,s)(π,s), where the permutation π∈S16π∈S16​ reorders the template's entries and the vector s∈{±1}16s∈{±1}16 flips some of their signs.7 We count both integers as parameters.
Fig. 06Each group of weights is a shared template, reordered, with some of its signs flipped. This example has four weights in a group. The model has 16.

This shrank the model from about 4M parameters to only 770K, while losing less than a point of accuracy (77.88% to 77.00%).
Step 7
Inserted code layers

To compress the network further, we wanted to let some of its basic skills degrade slightly, and to make up for that in code. When we compared the compressed models to the original on dev puzzles, the cells they got wrong involved simple geometric primitives that the original handles reliably, such as extending a ray until it hits a wall, or filling an enclosed region.

So we added a library of code layers, each implementing one primitive that appears in ARC-AGI-1: flood fill, rays that stop at walls, overlays, stamps, counting and so on. We chose them from those comparisons, adding a primitive when the compressed models had lost it.

We do not search for programs here. Each primitive is run separately on the worked examples, and is discarded unless it reproduces all of them. If the primitives that remain agree on an output for the new input, we add that output to the residual stream before the last block, as a hint. If they disagree, we add nothing. The last block is free to ignore the hint, and indeed sometimes does.
Fig. 07In this puzzle, every other grey cell should turn green. With the code layers on, our 305K model solves it. With them off, it gets one cell wrong. The original 19M model gets two cells wrong.

With the code layers in place, we shrank the first two blocks further, which took the model from 770K parameters to about 580K, and the score from 77.00% to 76.62%.
Step 8
Using SMT solvers for discrete switches

In Looped mdlARC, each attention head computes two softmaxes: one over the worked examples, and one over the puzzle being solved. A learned switch mixes the two. In most blocks the switch depends on everything the model has computed so far. In the first block it sees only the embedding of the current token, so it is a function of the token and the head. With 14 tokens and 6 heads, that is a table of 14×6=8414×6=84 numbers. In other words, it is small enough to write out in full.
Fig. 08The first block's switch, in full. On colours, every head reads the current puzzle. Three punctuation marks send some heads to the examples. The fourth, end of pair, blends the two, so we kept its six numbers. A rule of the form “these symbols and these heads” switches on a rectangle of cells. The buttons show that no rectangle covers two of the circled cells without also covering a cell that must stay off (hatched), so three rules are needed.

For 13 of the 14 tokens the switch is practically binary, which leaves 78 on/off decisions. We asked the Z3 solver for the shortest set of rules that reproduces all of them. Z3 proved that two rules are not enough, and found three that are: one test on the head number for each of three punctuation marks (the “Three tests” button above).

We replaced the learned switch with these three rules. None of the model's predictions changed on 288 dev puzzles, and the score stayed at 76.62%. We find the use of SAT/SMT solvers to be an interesting and useful technique when operating over discrete components within our models.
Step 9
Lattice codes for attention

Next, we replaced the permutation codes with a lattice code in the eleven largest attention matrices. Each group of 16 weights was approximated by an integer vector z∈Z16z∈Z16, multiplied by a scale shared by the whole row. We only allowed vectors with ∥z∥22≤280∥z∥22​≤280. There are fewer than 263263 of these (280 is the largest bound for which that holds), so each can be numbered, and a group was stored as that one 64-bit integer: one integer per group, where step 6 needed two. This shrank the model from about 580K parameters to 370K, and the score went from 76.62% to 74.88%.
Step 10
Using MILP solvers to simplify FFNs

Next, we simplified the sparse FFNs inside the loop. Each of their units computes u⋅SiLU⁡(g)u⋅SiLU(g), where the value uu and the gate gg are affine functions of the unit's inputs. Some units simplify exactly. A unit with a constant output folds into a bias, a unit with a constant gate becomes linear, and a unit with a constant value becomes a single SiLU.

Then we turned to heavy-duty solvers. For each remaining unit ii we fitted three single-input replacements: an affine function of uu, of gg, or of SiLU⁡(g)SiLU(g). Replacement kk of unit ii removes siksik​ parameters, and costs an error cikcik​: the variance it fails to explain on dev puzzles, weighted by the squared norm of the unit's outgoing weights. We formulated the following problem, and solved it with a MILP solver:
max⁡x ∑i,ksik xiks.t.∑kxik≤1,∑i,kcik xik≤B,xik∈{0,1}xmax​ i,k∑​sik​xik​s.t.k∑​xik​≤1,i,k∑​cik​xik​≤B,xik​∈{0,1}

That is, we chose at most one replacement per unit, removing as many parameters as possible within an error budget BB for each block. The solver simplified about a thousand of the 3,200 remaining units. Its objective adds up the units' errors and ignores how they interact, so we checked the result on held-out activations. Together, this took the model from 370K parameters to 334K, and the score stayed at 74.88%.
Step 11
Removing the shared templates

At this point, 36 smaller matrices were still stored as permutation codes, among them the early attention projections and the FFNs outside the loop. Moving them to lattice codes as well would let us delete the shared templates. Sadly, we noticed that using lattice codes on them dropped the accuracy of the network. Here is a dev puzzle it started getting wrong.
Fig. 09The model should draw a hollow rectangle. After this step, it draws a wall through the middle. At the circled cell, green beats black by a margin of 4.66. Patching in one attention head from the previous model makes black win by 16.42.

We found the cause with activation patching. At the first wrong cell, we replaced one activation at a time with its value in the previous model, until the right colour came back. The damage was in the first two blocks, where one integer vector per group is too coarse. The other blocks were barely affected.

So in the first two blocks, we gave each group a second integer vector, at one eighth the scale of the first. This cut the error in those matrices from about 7% to about 1%, for about 8K extra parameters. With this fix, the model solved the rectangle puzzle again. Removing the shared templates took the model from 334K parameters to 305K.

This brings us to our final ARC-AGI model. Only 305,203 parameters, and a score of 74.38% pass@2 on ARC-AGI-1.
Compressing Qwen4-35B-A3B

ARC is just a small testbed. Do these techniques work on a large language model? To show that they do, we tried them on Qwen4-35B-A3B.

This time we were interested in reasoning capability. We picked two benchmarks, LiveBench and MMLU-Pro, designed a devset for them, and ran the same experimental setup as in ARC-AGI. We required that the compressed models stay within 5% of the original on MMLU-Pro and on every LiveBench category.
Fig. 10Both compressed models stay within 5% of the original on every benchmark. The original scores 75.45% on LiveBench and 83.93% on MMLU-Pro. The model compressed for size scores 77.75% and 81.28%, and the model compressed for decode speed scores 75.14% and 83.88%.

First, we compressed it for size. The result stores 4.0 billion parameters, down from 56.8 billion, and uses nearly 4× less HBM. Then, we compressed Qwen a second time, this time with the goal of increasing decode speed. On a single B200 serving 80 concurrent requests, the result decodes more than 2× as many tokens per second (22,206 tok/s/GPU, whereas the original decodes only 10,692).
Comparison with quantised versions

The usual way to make a model cheaper to serve is to quantise it. So we compared our model compressed for decode speed against the public quantised releases of the same model, Qwen's FP8 and NVIDIA's NVFP4, along with Ternary Bonsai, a community ternary conversion, on the same B200 and the same test set, at 80 concurrent requests. Unlike many published results, this is a realistic measurement.8
Fig. 11Our model decodes 1.56× faster than NVFP4 and scores higher on LiveBench. All five models ran on a single B200 serving 80 concurrent requests. Ternary Bonsai ran in its own runtime, not in vLLM. The dashed lines mark 5% below the original on each benchmark. Hover over a bar for its score.

Quantisation alone buys a little speed and pays for it in accuracy. Both quantised releases fell below our threshold on language and on math, and Ternary Bonsai fell below it everywhere except on instruction following. We note that Bonsai is meant to reduce model size alone, and such aggressive quantisation, of course, costs accuracy. Interestingly, our size-compressed model retains its accuracy on LiveBench and MMLU-Pro, while being nearly 4× smaller than the original Qwen (and slightly smaller than Bonsai).

Targeted compression can open up new paths for inference optimisation; ones driven by the downstream task, in which the model itself is allowed to change. More generally, we think that this kind of technique, where large models are compressed algorithmically, through mechanistic intervention, for well-defined purposes, will become a standard part of how models are deployed.

Acknowledgements. The architecture we started from follows Mithil Vakde's Looped mdlARC and its open implementation.

1We count every stored weight as a parameter. Some of ours are 64-bit integers. The sparse layers also store about 420K position indices (i.e., not parameters), which we do not count as parameters, but do count for the size-in-bytes based comparison.

2The training recipe is on GitHub. Of course, we made sure to avoid contamination. Every ARC-AGI-2 puzzle that also appears in ARC-AGI-1 was removed from the training data.

3Every score in this post is pass@2 on the 400 tasks of the ARC-AGI-1 public evaluation set, which is the normal way of reporting performance on ARC. The model uses 80 variations of each puzzle (rotations, colour swaps and so on), votes, and submits two guesses per grid.

4The Chebyshev polynomials form an orthogonal basis of polynomials, used extensively in approximation theory: cutting a function's Chebyshev expansion off at degree nn gives a nearly optimal degree-nn approximation of it on an interval.

5Both steps matched the smaller model's internal activations and output probabilities to a larger model's. The second, at 4.3M parameters, put extra weight on positions where the model drew wrong pixels, and recovered four tasks. Its attention weights stayed frozen.

6Since we know which token sits at each position, AA is not strictly needed: BB alone can serve as a lookup table indexed by token. The next step does this for the value vectors.

7Geometrically, each group of 16 weights is a point in R16R16. Reordering coordinates and flipping signs are the reflection symmetries of the cube, and together they fold R16R16 onto a single cone: the vectors whose entries are non-negative and sorted. Each template is a point in that cone, and (π,s)(π,s) says which mirror image of the cone the group lies in. So the 1,024 stored templates act as a codebook of 1024⋅16!⋅2161024⋅16!⋅216 points.

8Decode speed is sometimes reported at batch size 1, which we find unrealistic.
